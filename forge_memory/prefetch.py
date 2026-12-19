"""Overlap one pinned diffusion weight transfer with the preceding CUDA operation."""

import torch

from . import LOG


class Prefetch:
    def __init__(self, component, device, linear_type):
        """Track only frozen, pinned matrices that fit Forge's offload allowance."""
        self.device = device
        self.weights = {}
        limit = min(128 * 1024**2, component.model.model_offload_buffer_memory // 2)
        for slot in component.slots:
            if not slot.parameter or slot.name != "weight" or type(slot.module) is not linear_type:
                continue
            if slot.module.weight_function or not slot.module.parameters_manual_cast:
                continue
            weight = slot.module._parameters.get(slot.name)
            if (type(weight) is torch.nn.Parameter and weight.device.type == "cpu"
                    and not weight.requires_grad and weight.ndim == 2 and weight.is_contiguous()
                    and weight.dtype in (torch.float16, torch.bfloat16)
                    and 1024**2 <= weight.nbytes <= limit and weight.is_pinned()):
                self.weights[id(weight)] = weight
        self.following = {}
        self.previous = None
        self.pending = None
        self.stream = None
        self.consumer = None
        self.buffers = []
        self.index = 0
        self.hits = 0
        self.transferred = 0

    def take(self, weight, dtype, device):
        """Consume an exact prediction and queue the successor observed on the last pass."""
        if device != self.device or dtype not in (None, weight.dtype) or id(weight) not in self.weights:
            return None
        current = torch.cuda.current_stream(device)
        if self.consumer is not None and current != self.consumer:
            return None
        result = None
        if self.pending is not None:
            source, tensor = self.pending
            self.pending = None
            current.wait_stream(self.stream)
            if source is weight:
                result = tensor
                self.hits += 1
                self.transferred += weight.nbytes
        if self.previous is not None:
            self.following[self.previous] = weight
        self.previous = id(weight)
        target = self.following.get(self.previous)
        if target is not None:
            self.queue(target, current)
        return result

    def queue(self, target, current):
        """Copy the predicted matrix on the transfer stream."""
        if self.stream is None:
            self.consumer = current
            size = max(w.nbytes for w in self.weights.values())
            try:
                self.stream = torch.cuda.Stream(device=self.device)
                self.buffers = [torch.empty(size, dtype=torch.uint8, device=self.device) for _ in range(2)]
            except torch.OutOfMemoryError:
                self.weights.clear()
                self.following.clear()
                return
        # Alternate slots. The previous linear on this compute stream has
        # finished using the older slot when the copy stream passes the fence.
        buffer = self.buffers[self.index][:target.nbytes].view(target.dtype).view_as(target)
        self.index ^= 1
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            buffer.copy_(target, non_blocking=True)
        self.pending = target, buffer

    def close(self):
        """Finish outstanding reads before Forge unregisters pinned CPU memory."""
        if self.stream is not None:
            self.stream.synchronize()
        self.buffers.clear()
        self.pending = None
        self.weights.clear()
        self.following.clear()
        if self.hits:
            LOG.info("Prefetched %d diffusion weights (%.2f GiB).", self.hits, self.transferred / 2**30)
            self.hits = 0
