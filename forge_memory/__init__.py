import inspect
import logging
import os
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

from .compatibility import POLICY_HOOKS, PREAD_HOOKS, supports

LOG = logging.getLogger("Forge Neo Memory")
SAFETENSORS_SUFFIXES = (".safetensors", ".sft")
PREAD = ContextVar("forge_memory_pread", default=False)


def install_pread(utils, explicit, loader):
    """Install the pread override if Safetensors exposes backend selection."""
    safetensors = getattr(utils, "safetensors", None)
    safe_open = getattr(safetensors, "safe_open", None)
    try:
        supported = "backend" in inspect.signature(safe_open).parameters
    except (TypeError, ValueError):
        supported = False
    if not supported:
        return False

    def use_pread(filename):
        return (explicit or PREAD.get()) and os.fsdecode(filename).lower().endswith(SAFETENSORS_SUFFIXES)

    @wraps(safe_open)
    def open_weights(filename, *args, **kwargs):
        """Select pread for Safetensors reads requested by the flag or load policy."""
        if use_pread(filename):
            kwargs["backend"] = "pread"
        return safe_open(filename, *args, **kwargs)

    # Keep Forge's validation, error translation, device handling and metadata path.
    utils.safetensors = SimpleNamespace(**vars(safetensors))
    utils.safetensors.safe_open = open_weights

    original = utils.load_torch_file

    @wraps(original)
    def load_file(ckpt, **kwargs):
        result = original(ckpt, **kwargs)
        if use_pread(ckpt):
            # Forge marks every CPU Safetensors read as mmap. Keeping a backup
            # of a pread buffer during GPU offload would retain real CPU RAM.
            weights = result[0] if kwargs.get("return_metadata") else result
            for tensor in weights.values():
                if tensor.is_cpu:
                    storage = tensor.untyped_storage()
                    if getattr(storage, "_forge_mmap", False):
                        del storage._forge_mmap
        return result

    utils.load_torch_file = load_file
    if loader.load_torch_file is original:
        loader.load_torch_file = load_file
    return True


def install():
    """Install the enabled memory hooks once after checking Forge compatibility."""
    from backend.args import args
    from modules.shared_cmd_options import cmd_opts

    mode = cmd_opts.forge_memory_mode
    explicit = cmd_opts.safetensors_pread
    if explicit and (args.disable_mmap or mode == "off"):
        raise SystemExit("Forge Neo Memory: --safetensors-pread conflicts with --disable-mmap or mode off.")
    if mode == "off":
        return

    from backend import loader, utils
    from backend.logging import setup_logger
    from modules import sd_models

    if getattr(loader, "_forge_memory_installed", False):
        return
    setup_logger(LOG)

    root = Path(loader.__file__).resolve().parents[1]
    native_pread = hasattr(args, "safetensors_pread")
    can_pread = False
    if native_pread:
        if explicit:
            LOG.info("Using Forge's native Safetensors pread option.")
    elif not args.disable_mmap and (explicit or mode == "auto") and supports(root, "Safetensors pread", PREAD_HOOKS):
        can_pread = install_pread(utils, explicit, loader)
    if explicit and not (native_pread or can_pread):
        LOG.warning("--safetensors-pread is unavailable. Using Forge's default Safetensors backend.")
        explicit = False

    staged = None
    policy = False
    if mode != "standard":
        original = getattr(loader, "forge_loader", None)
        if not callable(original) or getattr(sd_models, "forge_loader", None) is not original:
            LOG.warning("Forge's model reload no longer uses the expected loader. Using Forge's standard loader.")
        elif supports(root, "Memory policy", POLICY_HOOKS):
            from .policy import install_policy

            staged = install_policy(root, loader, sd_models, args, mode, can_pread, explicit)
            policy = True
    loader._forge_memory_installed = True
    pread = "native" if native_pread else "enabled" if explicit else "available" if can_pread else "off"
    LOG.info(
        "Mode=%s | policy=%s | pread=%s | staging=%s | disk=%s | RAM cache=%s | encoder sharing=%s | CUDA prefetch=%s",
        mode, status(policy), pread, status(staged), status(staged and staged.disk_supported),
        status(staged and staged.cache_enabled), status(staged and staged.conditioning_supported),
        status(staged and staged.prefetch_supported),
        extra={"highlighter": None},  # Keep Rich from coloring each key=value pair.
    )


def status(available):
    """Report startup eligibility without promising use on a specific checkpoint."""
    return "available" if available else "off"
