import ctypes
import gc
import os
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

from . import LOG, PREAD, SAFETENSORS_SUFFIXES

GIB = 1024 ** 3


@dataclass(frozen=True)
class Budget:
    physical: int
    commit: int | None
    commit_limit: int | None = None


def memory_budget():
    """Return available RAM and, on Windows, commit headroom and the commit limit.

    Return None if the Windows memory counters cannot be read.
    """
    if os.name == "nt":
        from ctypes import wintypes

        class PerformanceInfo(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                *((name, ctypes.c_size_t) for name in (
                    "commit_total", "commit_limit", "commit_peak", "physical_total",
                    "physical_available", "system_cache", "kernel_total", "kernel_paged",
                    "kernel_nonpaged", "page_size",
                )),
                ("handles", wintypes.DWORD), ("processes", wintypes.DWORD), ("threads", wintypes.DWORD),
            ]

        info = PerformanceInfo()
        info.cb = ctypes.sizeof(info)
        if ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo(ctypes.byref(info), info.cb):
            return Budget(
                info.physical_available * info.page_size,
                (info.commit_limit - info.commit_total) * info.page_size,
                info.commit_limit * info.page_size,
            )
        return None

    import psutil

    return Budget(psutil.virtual_memory().available, None)


def allocation_error(error, torch):
    """Recognize host or device allocation failures eligible for a staged retry."""
    if isinstance(error, (MemoryError, torch.OutOfMemoryError)):
        return True
    if isinstance(error, OSError):
        return getattr(error, "winerror", None) in (8, 14, 1455) or error.errno == 12
    message = str(error).lower()
    if type(error).__name__ == "SafetensorError":
        return "os error 1455" in message or "code: 1455," in message
    return isinstance(error, RuntimeError) and any(text in message for text in (
        "defaultcpuallocator: can't allocate memory", "defaultcpuallocator: not enough memory",
        "cuda out of memory", "the paging file is too small", "not enough virtual memory",
        "couldn't allocate memory for the cpu allocator",
    ))


def use_pread(budget, total, largest, reserve, capable):
    """Choose pread when its estimate fits RAM and commit but mmap exceeds commit."""
    # Private file mappings may charge commit in addition to converted weights.
    pread_peak = total + largest + reserve
    mapped_commit = pread_peak + total
    return bool(
        capable and budget and budget.commit is not None
        and pread_peak <= budget.commit < mapped_commit
        and total + reserve <= budget.physical
    )


def install_policy(root, loader, sd_models, args, mode, can_pread, explicit):
    """Wrap Forge's loader and its compatible WebUI alias with the memory policy."""
    import torch
    from backend.args import dynamic_args

    from . import staging

    memory = loader.memory_management
    staged = None
    if not args.disable_mmap:
        staged = staging.install(root, loader, args, mode in ("auto", "disk"), enable_prefetch=mode == "auto")
    if staged:
        staged.cache_enabled = mode == "auto"
    original = loader.forge_loader

    @wraps(original)
    def load_model(checkpoint, additional_state_dicts=None):
        """Load a checkpoint and its companion files under the selected policy.

        Auto mode estimates RAM and commit use to pick a loading strategy.
        A recognized allocation failure in a standard load can trigger one
        staged retry when the files support it.
        """
        if staged:
            staged.release()
        paths = [Path(checkpoint), *(Path(p) for p in (additional_state_dicts or []))]
        sizes = [path.stat().st_size for path in paths]
        total, largest = sum(sizes), max(sizes)
        budget = memory_budget()
        resident = sum(
            item.model_loaded_memory() for item in memory.current_loaded_models
            if item.model is not None
        )
        reserve = max(2 * GIB, int(memory.extra_reserved_memory())) + resident
        unet_dtype = dynamic_args.forge_unet_storage_dtype
        wide_copy = args.force_fp32 or args.fp32_unet or args.fp32_text_enc or args.fp32_vae or unet_dtype == torch.float32
        physical_peak = total + largest * (2 if wide_copy else 1) + reserve
        commit_peak = physical_peak + (total if os.name == "nt" and not explicit else 0)
        fits = budget is None or (
            budget.physical >= physical_peak and (budget.commit is None or budget.commit >= commit_peak)
        )
        candidate = None
        reason = "estimated eager load fits the available memory budget"
        if mode in ("staged", "disk") or (mode == "auto" and not fits):
            candidate = staged.inspect(paths) if staged else None
            if mode == "auto":
                commit = f"{budget.commit / GIB:.1f} GiB" if budget.commit is not None else "unavailable"
                reason = (
                    f"eager estimate {physical_peak / GIB:.1f} GiB RAM / {commit_peak / GIB:.1f} GiB commit, "
                    f"available {budget.physical / GIB:.1f} GiB RAM / {commit} commit"
                )
            else:
                reason = "explicit startup selection"
            if candidate is None:
                reason += "; staging is unavailable for this model or configuration"
        elif budget is None:
            reason = "memory budget is unavailable"

        if candidate is not None:
            use_disk = mode == "disk"
            if mode == "auto" and staged.disk_supported and sizes[0] == largest and memory.get_torch_device().type == "cuda":
                staged_peak = largest + reserve
                host_budget = budget.physical if budget.commit is None else min(budget.physical, budget.commit)
                if staged_peak > host_budget:
                    use_disk = True
                    reason += f"; estimated diffusion stage needs {staged_peak / GIB:.1f} GiB"
            if use_disk and not staged.disk_supported:
                reason += "; disk hooks are unavailable"
                use_disk = False
            LOG.info("%s mode selected for %s (%s).", "Disk" if use_disk else "Staged", paths[0].name, reason)
            try:
                return staged.build(original, checkpoint, additional_state_dicts, candidate, disk=use_disk)
            except staging.UnsupportedStage as error:
                reason = f"{reason}; {error}"
            gc.collect()
            memory.soft_empty_cache(force=True)

        all_safe = all(path.suffix.lower() in SAFETENSORS_SUFFIXES for path in paths)
        auto_pread = mode == "auto" and all_safe and use_pread(
            budget, total, largest * (2 if wide_copy else 1), reserve, can_pread,
        )
        backend = "pread" if explicit or auto_pread else "Forge backend"
        if auto_pread:
            reason += "; pread fits the estimated RAM and commit budgets"
        LOG.info("Standard mode with %s selected for %s (%s).", backend, paths[0].name, reason)
        token = PREAD.set(auto_pread)
        try:
            return original(checkpoint, additional_state_dicts=additional_state_dicts)
        except Exception as error:
            if mode != "auto" or not staged or candidate is not None or not allocation_error(error, torch):
                raise
            error.__traceback__ = None
            failure = error
        finally:
            PREAD.reset(token)

        memory.unload_all_models()
        gc.collect()
        memory.soft_empty_cache(force=True)
        candidate = staged.inspect(paths)
        if candidate is None:
            raise failure
        LOG.warning("Standard model load ran out of memory. Retrying once in staged mode.")
        try:
            return staged.build(original, checkpoint, additional_state_dicts, candidate)
        except staging.UnsupportedStage as error:
            raise failure from error

    loader.forge_loader = load_model
    sd_models.forge_loader = load_model
    return staged
