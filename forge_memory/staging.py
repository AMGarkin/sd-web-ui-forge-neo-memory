import gc
import json
import os
import struct
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from threading import RLock
from time import perf_counter

import safetensors
import torch
from torch.overrides import TorchFunctionMode

from . import LOG, SAFETENSORS_SUFFIXES
from .compatibility import CONDITIONING_HOOKS, DISK_HOOKS, PREFETCH_HOOKS, STAGING_HOOKS, supports
from .prefetch import Prefetch

BUILD = ContextVar("forge_memory_build", default=None)
MOSS_CONDITIONING = ContextVar("forge_memory_moss_conditioning", default=None)
VAE_PROJECTIONS = tuple(
    f"{side}.mid_block.attentions.0.{projection}.weight"
    for side in ("encoder", "decoder") for projection in ("to_q", "to_k", "to_v", "to_out.0")
)
DTYPES = {
    "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "BOOL": torch.bool,
    "I8": torch.int8, "U8": torch.uint8, "F8_E8M0": torch.float8_e8m0fnu,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}


class UnsupportedStage(Exception):
    pass


@dataclass
class EncoderPlacement:
    patcher: object
    loaded: object = None
    patches_uuid: object = None


def version(stat):
    """Derive a file version from its device, inode, size, and modification time."""
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@dataclass(frozen=True)
class Weight:
    path: Path
    version: tuple
    offset: int
    size: int
    shape: tuple
    dtype: torch.dtype


@dataclass
class FileWeights:
    metadata: dict
    entries: dict

    @classmethod
    def inspect(cls, path):
        """Validate a Safetensors file and index its tensor byte ranges.

        Raise UnsupportedStage for unsupported storage or quantization and
        OSError if the file changes during inspection.
        """
        with path.open("rb") as file:
            stamp = version(os.fstat(file.fileno()))
            with safetensors.safe_open(path, framework="pt", device="cpu") as validated:
                metadata = validated.metadata() or {}
                keys = validated.keys()
                legacy_fp8 = any(key.endswith("scaled_fp8") for key in keys)
                packed = legacy_fp8 or any(key.endswith(".comfy_quant") for key in keys)
                if {"quantization", "quantization_config"} & metadata.keys():
                    raise UnsupportedStage("quantization metadata")
                if "_quantization_metadata" in metadata:
                    try:
                        layers = json.loads(metadata["_quantization_metadata"]).get("layers")
                    except (ValueError, AttributeError):
                        layers = None
                    if not isinstance(layers, dict) or not layers:
                        raise UnsupportedStage("quantization metadata")
                    packed = True
                length, = struct.unpack("<Q", file.read(8))
                header = json.loads(file.read(length))
            entries = {}
            for name in keys:
                item = header[name]
                dtype = DTYPES.get(item["dtype"])
                if (
                    dtype is None or name.endswith(".qweight")
                    or (not packed and (item["dtype"] in {"I8", "U8", "F8_E8M0"} or name.endswith((".weight_scale", ".input_scale"))))
                ):
                    raise UnsupportedStage("unsupported storage or quantization")
                if name.endswith(".comfy_quant") and (dtype != torch.uint8 or len(item["shape"]) != 1 or item["shape"][0] > 65536):
                    raise UnsupportedStage("unsupported layer quantization metadata")
                start, end = item["data_offsets"]
                if legacy_fp8 and name.endswith(".scale_input") and end - start != dtype.itemsize:
                    raise UnsupportedStage("legacy FP8 input scale is not scalar")
                entries[name] = Weight(path, stamp, 8 + length + start, end - start, tuple(item["shape"]), dtype)
            if stamp != version(path.stat()):
                raise OSError(f"Model file changed while inspecting it: {path}")
        return cls(metadata, entries)

    def placeholders(self):
        """Create meta tensors that carry their source offsets and track mutations."""
        result = {}
        legacy_fp8 = any(key.endswith("scaled_fp8") for key in self.entries)
        # Track in-place changes so a transformed placeholder cannot reload the original bytes.
        with torch.inference_mode(False), ExitStack() as stack:
            files = {}
            for key, weight in self.entries.items():
                # Diffusers VAE conversion reshapes these matrices into 1x1
                # kernels, losing the source attribute on meta tensor views.
                if key.endswith(".comfy_quant") or (
                    key in VAE_PROJECTIONS and len(weight.shape) == 2 and weight.size <= 4 * 1024**2
                ):
                    result[key] = read_weight(stack, files, weight)
                    continue
                if legacy_fp8 and key.endswith(".scale_input"):
                    tensor = read_weight(stack, files, weight)
                else:
                    tensor = torch.empty(weight.shape, dtype=weight.dtype, device="meta")
                tensor._forge_memory_weight = weight
                result[key] = tensor
        return result


def open_weight(stack, files, weight):
    """Reuse a weight file handle or open and validate it on first use."""
    if weight.path not in files:
        file = stack.enter_context(weight.path.open("rb", buffering=0))
        if weight.version != version(os.fstat(file.fileno())):
            raise OSError(f"Model file changed after it was loaded: {weight.path}. Reload the model.")
        files[weight.path] = file
    return files[weight.path]


def byte_view(tensor):
    """Expose a CPU tensor's storage as a flat byte view for direct reads."""
    return memoryview(tensor.reshape(-1).view(torch.uint8).numpy())


def read_exact(file, offset, target):
    """Fill the target from a file offset and raise OSError on premature EOF."""
    file.seek(offset)
    while target:
        received = file.readinto(target)
        if not received:
            raise OSError(f"Incomplete Safetensors weight read from {file.name}")
        target = target[received:]


def read_weight(stack, files, source):
    """Read one tensor in its exact checkpoint representation."""
    file = open_weight(stack, files, source)
    tensor = torch.empty(source.shape, dtype=source.dtype, device="cpu")
    read_exact(file, source.offset, byte_view(tensor))
    return tensor


@dataclass(frozen=True)
class PackedPart:
    source: Weight
    shape: tuple
    dtype: torch.dtype
    cast: bool

    def read(self, stack, files):
        """Restore a packed tensor with Forge's cast or byte view."""
        tensor = read_weight(stack, files, self.source)
        if self.cast:
            return tensor.to(self.dtype)
        if tensor.dtype != self.dtype:
            tensor = tensor.view(self.dtype)
        return tensor.reshape(self.shape)


@dataclass(frozen=True)
class PackedWeight:
    tensor_type: type
    context: dict
    parts: dict
    shape: tuple
    stride: tuple

    @property
    def primary(self):
        """Return the checkpoint source of the packed data."""
        return self.parts["_qdata"].source

    def tensor(self, stack=None, files=None):
        """Build the same Forge tensor on meta or from checkpoint bytes on CPU."""
        inner = {
            name: (torch.empty(part.shape, dtype=part.dtype, device="meta") if stack is None else part.read(stack, files))
            if isinstance(part, PackedPart) else part
            for name, part in self.parts.items()
        }
        return self.tensor_type.__tensor_unflatten__(inner, self.context, self.shape, self.stride)


class PackedSources(TorchFunctionMode):
    """Follow Forge's dtype casts and byte views while it builds packed weights."""

    def __init__(self, state_dict):
        """Index untouched checkpoint tensors by storage identity."""
        self.storage = {
            value.untyped_storage()._cdata: (value, source, False)
            for value in state_dict.values()
            if (source := getattr(value, "_forge_memory_weight", None)) is not None
            and not value._version
        }

    def __torch_function__(self, func, types, args=(), kwargs=None):
        """Preserve file provenance through casts and packed parameter detaches."""
        result = func(*args, **(kwargs or {}))
        if func in (torch.Tensor.to, torch.Tensor.float):
            entry = self.storage.get(args[0].untyped_storage()._cdata)
            if entry is not None and result.is_meta and result is not args[0]:
                _, source, cast = entry
                if not cast and args[0].dtype == source.dtype and self.part(args[0]).shape == source.shape:
                    self.storage[result.untyped_storage()._cdata] = (result, source, True)
        elif func is torch.Tensor.detach and getattr(args[0], "_qdata", None) is not None:
            # Comfy Kitchen clones the layout parameters when torch wraps the weight in a Parameter.
            names, _ = args[0].__tensor_flatten__()
            result.__tensor_flatten__()
            for name in names:
                before, after = getattr(args[0], name), getattr(result, name)
                entry = self.storage.get(before.untyped_storage()._cdata)
                if entry is not None:
                    self.part(before)
                    self.storage[after.untyped_storage()._cdata] = (after, *entry[1:])
        return result

    def part(self, tensor):
        """Verify that a tensor can be replayed from its full checkpoint byte range."""
        entry = self.storage.get(tensor.untyped_storage()._cdata)
        if entry is None:
            raise UnsupportedStage("Forge transformed a packed tensor during loading")
        original, source, cast = entry
        if tensor.storage_offset() or not tensor.is_contiguous() or tensor._version:
            raise UnsupportedStage("Forge changed the layout of a packed tensor")
        if cast and (tuple(tensor.shape) != source.shape or tensor.dtype != original.dtype):
            raise UnsupportedStage("Forge changed the layout of a cast packed tensor")
        if not cast and tensor.numel() * tensor.element_size() != source.size:
            raise UnsupportedStage("Forge changed the layout of a packed tensor")
        return PackedPart(source, tuple(tensor.shape), tensor.dtype, cast)

    def weight(self, tensor):
        """Capture a Forge layout and the sources of its packed data and scales."""
        names, context = tensor.__tensor_flatten__()
        parts = {}
        for name in names:
            value = getattr(tensor, name)
            parts[name] = self.part(value) if value.is_meta else value
        if not isinstance(parts.get("_qdata"), PackedPart):
            raise UnsupportedStage("Forge did not preserve the deferred packed weight")
        return PackedWeight(type(tensor), context, parts, tuple(tensor.shape), tensor.stride())


@dataclass
class Slot:
    module: torch.nn.Module
    name: str
    parameter: bool
    source: Weight
    dtype: torch.dtype

    def put(self, tensor):
        """Replace the module buffer or install the tensor as a frozen parameter."""
        if self.parameter:
            # Reuse frozen parameters as-is. Rewrapping a cached QuantizedTensor
            # calls detach across inference modes and can fail on its version counter.
            if not isinstance(tensor, torch.nn.Parameter) or tensor.requires_grad:
                tensor = torch.nn.Parameter(tensor, requires_grad=False)
            self.module._parameters[self.name] = tensor
        else:
            self.module._buffers[self.name] = tensor

    def evict(self):
        """Replace the slot's resident tensor with a meta placeholder."""
        if isinstance(self.source, PackedWeight):
            self.put(self.source.tensor())
        else:
            self.put(torch.empty(self.source.shape, dtype=self.dtype, device="meta"))


class Stage:
    def __init__(self, name, patcher, records):
        """Attach deferred slots to a Forge component and order them by file offset."""
        self.name = name
        self.model = patcher.model
        self.devices = {patcher.load_device, patcher.offload_device}
        self.slots = []
        self.disk = None
        self.streamed = set()
        self.versions = None
        self.host_bytes = 0
        self.patched = False
        self.host_parameters = []
        self.model._forge_memory_stage = self
        for module, key, parameter, source in records:
            table = module._parameters if parameter else module._buffers
            self.slots.append(Slot(module, key, parameter, source, table[key].dtype))
        self.slots.sort(key=self.file_order)

    @staticmethod
    def file_order(slot):
        """Order slots by the location of their main checkpoint tensor."""
        source = slot.source.primary if isinstance(slot.source, PackedWeight) else slot.source
        return source.path, source.offset

    def enable_cache(self, versions):
        """Estimate CPU storage including packed scales and dtype conversions."""
        self.versions = versions
        for slot in self.slots:
            if isinstance(slot.source, PackedWeight):
                for part in slot.source.parts.values():
                    if isinstance(part, PackedPart):
                        size = part.source.size
                        if part.cast:
                            size = size // part.source.dtype.itemsize * part.dtype.itemsize
                        self.host_bytes += size
            else:
                self.host_bytes += slot.source.size // slot.source.dtype.itemsize * slot.dtype.itemsize

    def cpu_weights(self):
        """Only reuse complete, unpinned components with their original layout."""
        weights = []
        for slot in self.slots:
            table = slot.module._parameters if slot.parameter else slot.module._buffers
            tensor = table.get(slot.name)
            if (tensor is None or tensor.device.type != "cpu" or tensor.dtype != slot.dtype
                    or tuple(tensor.shape) != slot.source.shape or tensor.is_pinned()):
                return None
            weights.append(tensor)
        return weights

    def remember_host_parameters(self):
        """Retain original storage without copying frozen tensors before CUDA placement."""
        self.host_parameters = [
            (slot, slot.module._parameters[slot.name].detach())
            for slot in self.slots if slot.parameter and not slot.module._parameters[slot.name].requires_grad
        ]

    def unload(self, item):
        """Restore clean CUDA parameters from RAM before Forge moves the rest to CPU."""
        originals, self.host_parameters = self.host_parameters, []
        patcher = item.model
        if (not originals or self.patched or patcher.patches or patcher.backup or patcher.weight_wrapper_patches
                or patcher.offload_device.type != "cpu"):
            return item.model_unload()
        replaced = []
        try:
            for slot, cpu in originals:
                current = slot.module._parameters[slot.name]
                if current.device.type == "cuda" and current.shape == cpu.shape and current.dtype == cpu.dtype:
                    replaced.append((slot, current))
                    slot.put(cpu)
            return item.model_unload()
        except BaseException:
            for slot, tensor in replaced:
                slot.module._parameters[slot.name] = tensor
            raise

    def fill(self):
        """Load the component's live, non-streamed slots into CPU memory.

        Read each tensor in its checkpoint dtype, then cast it to the slot dtype.
        """
        started = perf_counter()
        modules = set(self.model.modules())
        self.slots = [slot for slot in self.slots if slot.module in modules]
        with ExitStack() as stack:
            files = {}
            for slot in self.slots:
                if slot.module in self.streamed:
                    continue
                source = slot.source
                if isinstance(source, PackedWeight):
                    slot.put(source.tensor(stack, files))
                else:
                    slot.put(read_weight(stack, files, source).to(slot.dtype))
        LOG.info("Loaded %s weights in %.2f seconds.", self.name, perf_counter() - started)

    def evict(self):
        """Close disk streaming resources and restore the component's meta slots."""
        if self.disk:
            self.disk.close()
        for slot in self.slots:
            slot.evict()


class Build:
    def __init__(self, files):
        """Track the inspected files and deferred assignments for one Forge load."""
        self.files = files
        self.components = {}
        self.defer = False

    @torch.inference_mode(False)
    def register(self, model, state_dict, ignore_errors, ignore_start, log_name, *, preserve_embedding_dtype=True):
        """Assign a component's state dict and record the sources of deferred slots.

        Reject transformed placeholders whose original bytes cannot be replayed.
        Report missing and unused keys after applying Forge's ignore filters.
        """
        from backend.operations import ForgeOperations

        assignments = dict(state_dict)
        records = []
        packed_layers = {key.removesuffix(".comfy_quant") for key in state_dict if key.endswith(".comfy_quant")}
        for module_name, module in model.named_modules():
            for parameter, table in ((True, module._parameters), (False, module._buffers)):
                for key, target in table.items():
                    if target is None:
                        continue
                    name = f"{module_name}.{key}" if module_name else key
                    if key == "weight" and isinstance(module, ForgeOperations.RMSNorm):
                        scale = f"{module_name}.scale" if module_name else "scale"
                        if scale in state_dict:
                            name = scale
                    value = state_dict.get(name)
                    if value is None:
                        if target.is_meta:
                            table[key] = torch.zeros_like(target, device="cpu")
                            if parameter:
                                table[key] = torch.nn.Parameter(table[key], requires_grad=False)
                        continue
                    if key == "weight" and module_name in packed_layers:
                        continue
                    if not isinstance(value, torch.Tensor):
                        raise UnsupportedStage("a loader target requires a non-tensor payload")
                    source = getattr(value, "_forge_memory_weight", None)
                    if value.is_meta and (source is None or value._version):
                        raise UnsupportedStage(f"a loader transform changed the original tensor layout for {name}")
                    dtype = target.dtype
                    # Match Forge's embedding policy without materializing deferred weights.
                    if (key == "weight" and isinstance(module, ForgeOperations.Embedding)
                            and module.parameters_manual_cast and hasattr(module, "out_dtype")
                            and value.shape == target.shape):
                        output = module.out_dtype or target.dtype
                        dtype = value.dtype if preserve_embedding_dtype and value.dtype in (torch.float16, torch.bfloat16) else output
                        module.out_dtype = output if dtype != output else None
                    assignments[name] = value.to(dtype)
                    if source is not None:
                        records.append((module, key, parameter, source))

        if packed_layers:
            from backend.quant_ops import QuantizedTensor

            if not all(hasattr(QuantizedTensor, name) for name in ("__tensor_flatten__", "__tensor_unflatten__")):
                raise UnsupportedStage("this Comfy Kitchen version does not expose packed tensor parts")
            with PackedSources(state_dict) as sources:
                missing, unexpected = model.load_state_dict(assignments, strict=False, assign=True)
            recorded = {(module, key) for module, key, _, _ in records}
            for module_name, module in model.named_modules():
                if module_name in packed_layers and not isinstance(getattr(module, "weight", None), QuantizedTensor):
                    raise UnsupportedStage("Forge did not construct a packed layer")
                for parameter, table in ((True, module._parameters), (False, module._buffers)):
                    for key, value in table.items():
                        if value is None or not value.is_meta or (module, key) in recorded:
                            continue
                        if isinstance(value, QuantizedTensor):
                            source = sources.weight(value)
                        else:
                            part = sources.part(value)
                            if part.shape != part.source.shape or (not part.cast and part.dtype != part.source.dtype):
                                raise UnsupportedStage("Forge changed a deferred parameter's byte layout")
                            source = part.source
                        records.append((module, key, parameter, source))
        else:
            missing, unexpected = model.load_state_dict(assignments, strict=False, assign=True)
        prefixes = (ignore_start,) if isinstance(ignore_start, str) else tuple(ignore_start or ())
        missing = [key for key in missing if key not in ignore_errors and not key.startswith(prefixes)]
        unexpected = [key for key in unexpected if not key.startswith(prefixes)]
        if missing:
            LOG.warning("%s missing keys: %s", log_name or type(model).__name__, missing)
        if unexpected:
            LOG.debug("%s unused keys: %s", log_name or type(model).__name__, unexpected)
        if records:
            self.components[model] = records


def bind_components(objects, build):
    """Match every deferred slot to exactly one Forge component."""
    components = (
        ("diffusion model", objects.unet),
        ("text encoder", getattr(objects.clip, "patcher", None)),
        ("VAE", getattr(objects.vae, "patcher", None)),
        ("vision encoder", getattr(getattr(objects, "clipvision", None), "patcher", None)),
    )
    assigned = set()
    stages = []
    for name, patcher in components:
        if patcher is None:
            continue
        modules = set(patcher.model.modules())
        owned = modules & build.components.keys()
        records = [record for module in owned for record in build.components[module]]
        expected = {(module, key, parameter): source.shape for module, key, parameter, source in records}
        placeholders = {
            (module, key, parameter): tuple(value.shape)
            for module in modules
            for parameter, table in ((True, module._parameters), (False, module._buffers))
            for key, value in table.items()
            if value is not None and value.is_meta
        }
        if placeholders != expected:
            raise UnsupportedStage(f"Forge changed the deferred {name} layout")
        if records:
            if owned & assigned:
                raise UnsupportedStage("model components share staged weights")
            assigned.update(owned)
            stages.append(Stage(name, patcher, records))
    if not stages or assigned != build.components.keys():
        raise UnsupportedStage("Forge did not expose a patcher for every deferred component")
    return stages


def file_versions(checkpoint, additional, files):
    """Use inspected versions for deferred weights and current versions for eager files."""
    return {
        path: next(iter(files[path].entries.values())).version if path in files else version(path.stat())
        for path in (Path(value).absolute() for value in (checkpoint, *(additional or ())))
    }


def files_changed(files):
    """A missing backing file also invalidates the reload cache."""
    try:
        return any(version(path.stat()) != stamp for path, stamp in files.items())
    except FileNotFoundError:
        return True


class Staging:
    def __init__(self, memory, disk_supported=False):
        """Track active and retained components alongside Forge's memory manager."""
        self.memory = memory
        self.disk_supported = disk_supported
        self.cache_enabled = False
        self.prefetch = None
        self.cached = {}
        self.active = []
        self.failed_releases = set()
        self.retained = set()
        self.lock = RLock()

    def inspect(self, paths):
        """Return manifests for eligible files, or None when staging is unavailable.

        Leave unsupported formats and storage to Forge. Defer invalid Safetensors
        error reporting to Forge by declining the entire staged load.
        """
        files = {}
        for path in dict.fromkeys(path.absolute() for path in paths):
            if path.suffix.lower() not in SAFETENSORS_SUFFIXES:
                continue
            try:
                manifest = FileWeights.inspect(path)
            except UnsupportedStage as error:
                LOG.info("Using Forge's loader for %s: %s.", path.name, error)
                continue
            except safetensors.SafetensorError:
                # Forge owns error reporting for invalid weights.
                return None
            if manifest.entries:
                files[path] = manifest
        return files or None

    def build(self, original, checkpoint, additional, files, disk=False):
        """Build a Forge model with deferred weights and verify its component layout.

        Match each deferred tensor to a single Forge patcher. Enable eligible
        diffusion streaming when requested and record the model file versions.
        """
        build = Build(files)
        token = BUILD.set(build)
        try:
            try:
                model = original(checkpoint, additional_state_dicts=additional)
            except (NotImplementedError, RuntimeError) as error:
                message = str(error).lower()
                if any(marker in message for marker in (
                    "out of meta tensor", "meta tensors", "meta device", "device meta", "device type meta",
                )):
                    raise UnsupportedStage("the Forge loader needs tensor values during model construction") from error
                raise
            objects = getattr(model, "forge_objects", None)
            if objects is None:
                raise UnsupportedStage("the Forge model does not expose component patchers")
            stages = bind_components(objects, build)
            LOG.info("Deferred Forge components: %s.", ", ".join(stage.name for stage in stages))
            if disk and self.component(objects.unet) is not None:
                from .disk import install_disk

                install_disk(objects.unet)
            elif disk:
                LOG.info("The diffusion model uses Forge's loader. Other eligible components remain staged.")
            if self.component(getattr(objects.vae, "patcher", None)) is not None:
                for name in ("encode_first_stage", "decode_first_stage"):
                    function = getattr(model, name, None)
                    if function is not None:
                        setattr(model, name, self.wrap_vae(function, model))
            for name in ("get_learned_conditioning", "get_learned_conditioning_with_image"):
                function = getattr(model, name, None)
                if function is not None:
                    setattr(model, name, self.wrap_conditioning(function, model))
            model._forge_memory_versions = file_versions(checkpoint, additional, files)
            if self.cache_enabled and not disk:
                for stage in stages:
                    stage.enable_cache(model._forge_memory_versions)
            return model
        finally:
            BUILD.reset(token)

    @staticmethod
    def component(patcher):
        """Return the stage attached to a patcher's model, if present."""
        return getattr(getattr(patcher, "model", None), "_forge_memory_stage", None)

    def select(self, patchers):
        """Evict unneeded stages and load inactive stages requested by Forge.

        Keep retained components active and release all stages if a load fails.
        """
        pending = {}
        for patcher in patchers:
            component = self.component(patcher)
            if component is not None:
                pending[component] = pending.get(component, False) or bool(getattr(patcher, "patches", None))
        keep = set(pending) | self.retained
        self.release(keep - self.failed_releases, cache=True)
        if self.cached:
            needed = sum(stage.host_bytes for stage in pending if stage not in self.active and stage not in self.cached)
            if not self.has_room(needed):
                self.cached.clear()
        try:
            for component, patched in pending.items():
                if component in self.active:
                    component.patched |= patched
                else:
                    component.patched = patched
                    self.active.append(component)
                    weights = self.cached.pop(component, None)
                    if weights is None or files_changed(component.versions):
                        component.fill()
                    else:
                        for slot, tensor in zip(component.slots, weights, strict=True):
                            slot.put(tensor)
                        LOG.info("Reused %s weights from RAM.", component.name)
                    if (component.versions and component.name in ("text encoder", "diffusion model") and not patched
                            and any(device.type == "cuda" for device in component.devices)
                            and self.has_room(0)):
                        component.remember_host_parameters()
        except BaseException:
            self.release(suppress_errors=True)
            raise

    @contextmanager
    def retain(self, components):
        """Protect components from eviction by select for the duration of a call."""
        before = self.retained.copy()
        self.retained.update(components)
        try:
            yield
        finally:
            self.retained = before

    def wrap_vae(self, function, model):
        """Wrap VAE encode or decode to stage the required weights before use."""
        @wraps(function)
        def vae_method(*args, **kwargs):
            """Select the VAE under the staging lock and run the original method."""
            with self.lock:
                self.select([model.forge_objects.vae.patcher])
                return function(*args, **kwargs)
        return vae_method

    def wrap_conditioning(self, function, model):
        """Wrap conditioning so nested stage requests can share the text encoder."""
        @wraps(function)
        def conditioning(*args, **kwargs):
            """Retain the text encoder under the staging lock during conditioning."""
            with self.lock:
                clip = getattr(model.forge_objects.clip, "patcher", None)
                with self.retain([self.component(clip)]):
                    return function(*args, **kwargs)
        return conditioning

    @contextmanager
    def release_after(self, keep=()):
        """Preserve the generation error if cleanup also fails."""
        try:
            yield
        except BaseException:
            self.release(keep, suppress_errors=True)
            raise
        else:
            self.release(keep, cache=True)

    @staticmethod
    def has_room(needed):
        """Check whether RAM and system commit can cover the requested bytes and a 3 GiB reserve."""
        from .policy import GIB, memory_budget

        budget = memory_budget()
        required = needed + 3 * GIB
        return budget is not None and budget.physical >= required and (
            budget.commit is None or budget.commit >= required
        )

    def release(self, keep=(), suppress_errors=False, cache=False):
        """Try every requested stage and report the first cleanup failure."""
        failure = None
        if self.prefetch is not None:
            pending, self.prefetch = self.prefetch, None
            try:
                pending.close()
            except BaseException as error:
                if suppress_errors:
                    LOG.exception("Failed to finish CUDA prefetch")
                else:
                    failure = error
        if not cache or (self.cached and not self.has_room(0)):
            self.cached.clear()
        for stage in self.active[:]:
            if stage in keep:
                continue
            try:
                self.release_component(stage, cache)
            except BaseException as error:
                if stage in self.active:
                    self.failed_releases.add(stage)
                if suppress_errors or failure is not None:
                    LOG.exception("Failed to release %s", stage.name)
                else:
                    failure = error
        if failure is not None:
            raise failure

    def release_component(self, stage, cache=False):
        """Synchronize devices, unload the component from Forge, and evict its weights.

        Clear cached allocations after removing the stage from the active list.
        """
        started = perf_counter()
        restored = True
        unloaded_any = False
        try:
            for device in stage.devices:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elif device.type == "xpu":
                    torch.xpu.synchronize(device)
            for item in self.memory.current_loaded_models[:]:
                if item.model is not None and item.model.model is stage.model:
                    patcher = item.model
                    unloaded = stage.unload(item)
                    unloaded_any = True
                    if stage.patched or getattr(patcher, "patches", None):
                        # Only reuse a patched component after Forge's full unpatch.
                        restored = restored and (
                            unloaded is True and getattr(patcher, "backup", None) == {}
                            and getattr(stage.model, "current_weight_patches_uuid", False) is None
                            and not getattr(stage.model, "model_lowvram", True)
                        )
                    self.memory.current_loaded_models.remove(item)
        except BaseException:
            # Leave failed unloads active for retry. Replacing live device
            # parameters with meta tensors would invalidate Forge's model.
            if stage.disk:
                try:
                    stage.disk.close()
                except BaseException:
                    LOG.exception("Failed to close %s weight files", stage.name)
            raise
        stage.host_parameters.clear()
        # Forge has restored base weights and removed device patches at this point.
        if cache and stage.versions and restored and (unloaded_any or not stage.patched) and self.has_room(0):
            weights = stage.cpu_weights()
            if weights is not None:
                self.cached[stage] = weights
        stage.evict()
        self.active.remove(stage)
        self.failed_releases.discard(stage)
        if stage not in self.cached:
            gc.collect()
        self.memory.soft_empty_cache(force=True)
        if any(device.type in {"cuda", "xpu"} for device in stage.devices):
            accelerator_memory = getattr(getattr(torch, "accelerator", None), "memory", None)
            empty_host_cache = getattr(accelerator_memory, "empty_host_cache", None)
            if empty_host_cache is not None:
                empty_host_cache()
        LOG.info("Released %s weights in %.2f seconds.", stage.name, perf_counter() - started)


def install(root, loader, args, enable_disk, enable_prefetch=False):
    """Install staging hooks and return their manager when Forge supports them."""
    if args.gpu_only:
        LOG.info("Staging is unavailable with --gpu-only.")
        return None
    if not supports(root, "Staging", STAGING_HOOKS):
        return None

    from modules import processing, sd_models, sd_samplers_common, shared

    if getattr(processing, "forge_model_reload", None) is not sd_models.forge_model_reload:
        LOG.warning("Staging is unavailable: image processing uses a different model reload hook.")
        return None

    disk_supported = enable_disk and supports(root, "Disk streaming", DISK_HOOKS)
    stage = Staging(loader.memory_management, disk_supported)
    can_prefetch = (
        enable_prefetch and getattr(args, "pin_shared_memory", False)
        and (getattr(args, "cuda_stream", 0) or 0) >= 2
        and supports(root, "CUDA prefetch", PREFETCH_HOOKS)
    )
    stage.prefetch_supported = can_prefetch
    if can_prefetch:
        from backend.operations import ForgeOperations

        real_cast = stage.memory.cast_to

        @wraps(real_cast)
        def cast_to(weight, dtype=None, device=None, non_blocking=False, copy=False, *, context=None):
            """Use a fresh device copy for a predicted transfer, otherwise defer to Forge."""
            if stage.prefetch is not None and context is not None and non_blocking and not copy:
                tensor = stage.prefetch.take(weight, dtype, device)
                if tensor is not None:
                    return tensor
            return real_cast(weight, dtype, device, non_blocking, copy, context=context)

        stage.memory.cast_to = cast_to
    real_read = loader.load_torch_file
    real_assign = loader.load_state_dict
    real_ops = loader.using_forge_operations
    real_component = loader.load_huggingface_component
    real_load = stage.memory.load_models_gpu
    real_process = processing.process_images_inner
    real_reload = sd_models.forge_model_reload
    real_unload = sd_models.unload_model_weights
    real_cache_key = processing.StableDiffusionProcessing.cached_params
    real_setup = getattr(processing.StableDiffusionProcessing, "setup_conds", None)
    stage.conditioning_supported = supports(root, "Encoder sharing", CONDITIONING_HOOKS) and callable(real_setup)
    real_refiner = sd_samplers_common.apply_refiner
    real_preview = sd_samplers_common.single_sample_to_image

    @wraps(real_read)
    def read(path, *, safe_load=True, device=None, return_metadata=False):
        """Supply meta tensors for inspected files during a staged build."""
        build = BUILD.get()
        data = build.files.get(Path(path).absolute()) if build is not None else None
        if data is None:
            return real_read(path, safe_load=safe_load, device=device, return_metadata=return_metadata)
        tensors = data.placeholders()
        return (tensors, data.metadata) if return_metadata else tensors

    @wraps(real_assign)
    def assign(model, state_dict, ignore_errors=(), log_name=None, ignore_start=None, **options):
        """Record deferred assignments during component construction."""
        build = BUILD.get()
        if build is not None and build.defer:
            return build.register(model, state_dict, ignore_errors, ignore_start, log_name, **options)
        return real_assign(model, state_dict, ignore_errors, log_name, ignore_start, **options)

    @wraps(real_ops)
    def operations(**kwargs):
        """Construct deferred components on the meta device."""
        build = BUILD.get()
        if build is not None and build.defer:
            kwargs["device"] = torch.device("meta")
        return real_ops(**kwargs)

    @wraps(real_component)
    def load_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        """Scope deferred construction to components with meta weights."""
        build = BUILD.get()
        if build is None or not isinstance(state_dict, dict):
            return real_component(guess, component_name, lib_name, cls_name, repo_path, state_dict)
        build.defer = any(isinstance(value, torch.Tensor) and value.is_meta for value in state_dict.values())
        try:
            if build.defer and any(key.endswith(".qweight") for key in state_dict):
                raise UnsupportedStage("a component combines deferred and packed weights")
            return real_component(guess, component_name, lib_name, cls_name, repo_path, state_dict)
        finally:
            build.defer = False

    @wraps(real_setup)
    def setup_conds(self, *args, **kwargs):
        """Share encoder placement between prompts within one supported conditioning pass."""
        if not getattr(self.sd_model, "is_moss_image", False):
            return real_setup(self, *args, **kwargs)
        token = MOSS_CONDITIONING.set(EncoderPlacement(self.sd_model.forge_objects.clip.patcher))
        try:
            return real_setup(self, *args, **kwargs)
        finally:
            MOSS_CONDITIONING.reset(token)

    @wraps(real_load)
    def load_models(models, memory_required=0, force_patch_weights=False, minimum_memory_required=None, force_full_load=False):
        """Prepare weights for requested models and their dependent patchers.

        Set the active disk patchers and account for temporary streamed layer
        memory before handing device placement back to Forge.
        """
        with stage.lock:
            models = list(models)
            requested = list(models)
            requested.extend(child for patcher in models for child in patcher.model_patches_models())
            session = MOSS_CONDITIONING.get()
            reuse = (
                session is not None and len(requested) == 1 and requested[0] is session.patcher
                and not memory_required and minimum_memory_required is None
                and not force_patch_weights and not force_full_load
            )
            if session is not None:
                uuid = getattr(session.patcher, "patches_uuid", None)
                if reuse and session.loaded is not None and session.patches_uuid == uuid and any(
                    item is session.loaded and item.model is session.patcher for item in stage.memory.current_loaded_models
                ):
                    return
                session.loaded = None
            stage.select(requested)
            streamed_bytes = 0
            for patcher in dict.fromkeys(requested):
                component = getattr(patcher.model, "_forge_memory_stage", None)
                if component is not None and component.disk is not None:
                    component.disk.patcher = patcher
                    streamed_bytes += component.disk.max_layer_bytes
            if minimum_memory_required is not None:
                minimum_memory_required += streamed_bytes
            try:
                result = real_load(
                    models, memory_required=memory_required + streamed_bytes,
                    force_patch_weights=force_patch_weights, minimum_memory_required=minimum_memory_required,
                    force_full_load=force_full_load,
                )
                if reuse:
                    session.loaded = next((item for item in stage.memory.current_loaded_models if item.model is session.patcher), None)
                    session.patches_uuid = uuid
                if can_prefetch and stage.cache_enabled and len(requested) == 1:
                    patcher = models[0]
                    component = stage.component(patcher)
                    if (component is not None and component.name == "diffusion model"
                            and not component.disk and not component.patched and patcher.load_device.type == "cuda"
                            and getattr(component.model, "model_offload_buffer_memory", 0)):
                        stage.prefetch = Prefetch(component, patcher.load_device, ForgeOperations.Linear)
                return result
            except BaseException:
                stage.release(suppress_errors=True)
                raise

    @wraps(real_preview)
    def preview(*args, **kwargs):
        """Preserve active stages during preview and release any loaded for it."""
        with stage.lock:
            active = stage.active[:]
            with stage.retain(active), stage.release_after(active):
                return real_preview(*args, **kwargs)

    @wraps(real_process)
    def process(*args, **kwargs):
        """Serialize image processing with stage changes and always release weights."""
        with stage.lock, stage.release_after():
            return real_process(*args, **kwargs)

    @wraps(real_reload)
    def reload_model():
        """Invalidate Forge's reload cache if a backing file changed or disappeared."""
        with stage.lock:
            model = sd_models.model_data.sd_model
            files = getattr(model, "_forge_memory_versions", {})
            if files_changed(files):
                LOG.info("A staged model file changed. Reloading its weights.")
                stage.release()
                sd_models.model_data.forge_hash = ""
            return real_reload()

    @wraps(real_unload)
    def unload_model(*args, **kwargs):
        """Release staged weights before handing off to Forge's unload routine."""
        with stage.lock:
            stage.release()
            return real_unload(*args, **kwargs)

    @wraps(real_cache_key)
    def cache_key(self, *args, **kwargs):
        """Include staged file versions and text encoder patch identity in the cache key."""
        key = real_cache_key(self, *args, **kwargs)
        if (getattr(self.sd_model, "is_moss_image", False)
                and isinstance(self, processing.StableDiffusionProcessingTxt2Img)
                and key[2] is None and not self.enable_hr and not self.sd_model.ref_latents
                and self.sd_model.ini_latent is None and all("[" not in prompt for prompt in key[0])):
            # A static prompt in this integration uses the same conditioning at every step.
            # Scheduled edits and alternations use square brackets.
            key = (key[0], None, *key[2:])
            # Forge clones CLIP when a LoRA affects text. Only ignore LoRA
            # names/strengths while the original unpatched encoder is in use.
            original = getattr(self.sd_model, "forge_objects_original", None)
            clip = self.sd_model.forge_objects.clip
            if (original is not None and clip is original.clip and isinstance(key[3], dict)
                    and not clip.patcher.patches and not clip.patcher.weight_wrapper_patches
                    and getattr(clip.patcher, "patches_uuid", None) is not None):
                networks = {name: data for name, data in key[3].items() if name != "lora"}
                key = (*key[:3], networks, *key[4:], clip.patcher.patches_uuid)
        files = getattr(self.sd_model, "_forge_memory_versions", None)
        if files is None:
            return key
        clip = self.sd_model.forge_objects.clip
        patcher = getattr(clip, "patcher", None)
        return (*key, tuple(files.items()), getattr(patcher, "patches_uuid", None))

    @wraps(real_refiner)
    def apply_refiner(denoiser, x, sigma):
        """Use a full refiner reload for staged models to rebuild their weight sources."""
        opts = shared.opts
        if (
            not denoiser.p.refiner_checkpoint_info or not opts.refiner_fast_sd
            or not getattr(shared.sd_model, "_forge_memory_versions", None)
        ):
            return real_refiner(denoiser, x, sigma)
        # A file-backed layer must change its weight sources when the refiner checkpoint changes.
        with stage.lock:
            previous = opts.data["refiner_fast_sd"]
            opts.data["refiner_fast_sd"] = False
            try:
                switched = real_refiner(denoiser, x, sigma)
            finally:
                opts.data["refiner_fast_sd"] = previous
            if switched:
                LOG.info("Reloaded the refiner checkpoint and rebuilt its staged weight sources.")
            return switched

    loader.load_torch_file = read
    loader.load_state_dict = assign
    loader.using_forge_operations = operations
    loader.load_huggingface_component = load_component
    stage.memory.load_models_gpu = load_models
    sd_samplers_common.single_sample_to_image = preview
    processing.process_images_inner = process
    processing.StableDiffusionProcessing.cached_params = cache_key
    if stage.conditioning_supported:
        processing.StableDiffusionProcessing.setup_conds = setup_conds
    sd_samplers_common.apply_refiner = apply_refiner
    sd_models.forge_model_reload = reload_model
    sd_models.unload_model_weights = unload_model
    processing.forge_model_reload = reload_model
    return stage
