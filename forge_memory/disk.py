from contextlib import ExitStack
from functools import wraps
from os import fstat
from time import perf_counter

import torch

from . import LOG
from .staging import Weight, byte_view, open_weight, read_exact, version

PINNED_BYTES = 16 * 1024 ** 2
MIN_LAYER_BYTES = 4 * 1024 ** 2


class DiskWeights:
    def __init__(self):
        """Initialize per-stage file handles, transfer state, and read counters."""
        self.stack = ExitStack()
        self.files = {}
        self.buffer = None
        self.patcher = None
        self.seconds = 0.0
        self.bytes_read = 0
        self.max_layer_bytes = 0
        self.resident_bytes = 0

    def materialize(self, slot, device):
        """Read a weight into device memory through the reusable pinned CPU buffer.

        Validate the source file version and return the tensor in the slot's dtype.
        """
        source = slot.source
        started = perf_counter()
        file = open_weight(self.stack, self.files, source)
        if version(fstat(file.fileno())) != source.version:
            raise OSError(f"Model file changed during disk-backed sampling: {source.path}")
        if self.buffer is None:
            self.buffer = torch.empty(PINNED_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
        tensor = torch.empty(source.shape, dtype=source.dtype, device=device)
        target = tensor.reshape(-1).view(torch.uint8)
        for offset in range(0, source.size, PINNED_BYTES):
            length = min(PINNED_BYTES, source.size - offset)
            buffer = self.buffer[:length]
            read_exact(file, source.offset + offset, byte_view(buffer))
            self.seconds += perf_counter() - started
            # Blocking copy fences the current CUDA stream before the next read reuses the buffer.
            target[offset:offset + length].copy_(buffer, non_blocking=False)
            self.bytes_read += length
            started = perf_counter()
        return tensor.to(slot.dtype)

    def close(self):
        """Close weight files, release the pinned buffer, and report read totals."""
        try:
            self.stack.close()
        finally:
            self.files.clear()
            self.buffer = None
            self.patcher = None
        if self.bytes_read:
            LOG.info(
                "Disk mode read %.2f GiB in %.2f seconds of file reads with a %d MiB pinned buffer.",
                self.bytes_read / 2**30, self.seconds, PINNED_BYTES // 2**20,
            )
        self.seconds = 0.0
        self.bytes_read = 0


def install_disk(patcher):
    """Enable disk streaming for eligible CUDA diffusion linear layers.

    Exclude streamed layers from Forge's normal load list and model size estimate.
    """
    from backend.operations import ForgeOperations
    from backend.patcher.base import LowVramPatch, ModelPatcher

    stage = patcher.model._forge_memory_stage
    if patcher.load_device.type != "cuda":
        LOG.info("Disk mode requires CUDA. Using staged loading for the diffusion model.")
        return
    disk = DiskWeights()
    slots_by_module = {}
    for slot in stage.slots:
        slots_by_module.setdefault(slot.module, {})[slot.name] = slot

    streamed = set()
    streamed_bytes = 0
    for name, module in patcher.model.named_modules():
        slots = slots_by_module.get(module, {})
        if (
            type(module) is ForgeOperations.Linear
            and "weight" in slots
            and all(isinstance(slot.source, Weight) for slot in slots.values())
            and slots["weight"].source.size >= MIN_LAYER_BYTES
            and set(slots) == {key for key, value in module._parameters.items() if value is not None}
            and not module._buffers
        ):
            install_linear(module, name, slots, disk, LowVramPatch)
            streamed.add(module)
            # Earlier parameters stay live while a cast holds both representations.
            live = 0
            for slot in slots.values():
                source = slot.source
                live += source.size // source.dtype.itemsize * slot.dtype.itemsize
                temporary = source.size if source.dtype != slot.dtype else 0
                disk.max_layer_bytes = max(disk.max_layer_bytes, live + temporary)
            streamed_bytes += live

    if not streamed:
        LOG.info("No eligible diffusion weights for disk mode. Using staged loading.")
        return
    # Clones inherit model_size(), so subtract only once. Forge treats size=0
    # as uncached, including for a model whose weights are entirely streamed.
    disk.resident_bytes = max(0, patcher.model_size() - streamed_bytes)
    stage.disk = disk
    stage.streamed = streamed
    if getattr(ModelPatcher, "_forge_memory_disk", False):
        return

    original_list = ModelPatcher._load_list
    original_size = ModelPatcher.model_size

    @wraps(original_list)
    def load_list(self):
        """Filter streamed layers out of Forge's device-loading plan."""
        entries = original_list(self)
        component = getattr(self.model, "_forge_memory_stage", None)
        if component is not None and component.disk is not None:
            return [entry for entry in entries if entry[3] not in component.streamed]
        return entries

    @wraps(original_size)
    def model_size(self):
        """Report Forge's model size estimate minus the streamed weights."""
        component = getattr(self.model, "_forge_memory_stage", None)
        if component is not None and component.disk is not None:
            return component.disk.resident_bytes
        return original_size(self)

    ModelPatcher._load_list = load_list
    ModelPatcher.model_size = model_size
    ModelPatcher._forge_memory_disk = True


def install_linear(module, name, slots, disk, patch_type):
    """Hook a linear layer so its checkpoint weights are loaded during forward."""
    original_forward = module.forward
    original_apply = module._apply
    parameters = tuple((slot, f"{name}.{key}" if name else key, f"{key}_function") for key, slot in slots.items())

    @wraps(original_apply)
    def apply(function, recurse=True):
        """Skip device and dtype transforms while the layer's weights are on meta."""
        if module.weight.is_meta:
            return module
        return original_apply(function, recurse=recurse)

    @wraps(original_forward)
    def forward(x):
        """Run the layer with weights streamed to the input device.

        Install Forge's current patch functions for the call, then restore the
        original settings and evict the temporary weights even if forward fails.
        """
        patcher = disk.patcher
        if patcher is None:
            raise RuntimeError(f"Disk-backed layer used before Forge prepared the diffusion model: {name}")
        old_manual = module.parameters_manual_cast
        original_functions = module.weight_function, module.bias_function
        try:
            module.parameters_manual_cast = True
            for slot, full_key, attribute in parameters:
                slot.put(disk.materialize(slot, x.device))
                functions = patcher.weight_wrapper_patches.get(full_key, ())
                if full_key in patcher.patches:
                    functions = (patch_type(full_key, patcher.patches), *functions)
                setattr(module, attribute, functions)
            return original_forward(x)
        finally:
            module.parameters_manual_cast = old_manual
            module.weight_function, module.bias_function = original_functions
            for slot in slots.values():
                slot.evict()

    module._apply = apply
    # Forge's fused FP16 linear_input_act reads weight directly, bypassing
    # forward. Request its eager activation path for streamed linears only.
    module._full_precision_mm = True
    module.forward = forward
