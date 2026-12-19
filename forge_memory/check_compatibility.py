"""Check a Forge source tree without importing Forge or loading GPU dependencies."""

import argparse
from pathlib import Path

from . import compatibility as compat

FEATURES = {
    "Safetensors pread": compat.PREAD_HOOKS,
    "Memory policy": compat.POLICY_HOOKS,
    "Staging": compat.STAGING_HOOKS,
    "Encoder sharing": compat.CONDITIONING_HOOKS,
    "Disk streaming": compat.DISK_HOOKS,
    "CUDA prefetch": compat.PREFETCH_HOOKS,
}


def check(root):
    """Report each incompatible definition group and return the overall result."""
    passed = True
    for feature, hooks in FEATURES.items():
        failures = [hook for hook in hooks if not compat.supports(root, feature, (hook,))]
        print(f"{feature}: {len(hooks) - len(failures)}/{len(hooks)} checks passed")
        if failures:
            passed = False
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Forge Neo source directory")
    raise SystemExit(0 if check(parser.parse_args().root) else 1)
