import argparse
import sys


def preload(parser):
    """Register the extension's startup options and reject conflicting flags."""
    parser.add_argument(
        "--forge-memory-mode",
        choices=("auto", "standard", "staged", "disk", "off"),
        default="auto",
        help="Select Forge Neo Memory's loading policy (default: auto).",
    )
    if "--safetensors-pread" not in parser._option_string_actions:
        parser.add_argument(
            "--safetensors-pread",
            action="store_true",
            help="Read Safetensors into CPU buffers with the pread backend.",
        )

    switches = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    switches.add_argument("--safetensors-pread", action="store_true")
    switches.add_argument("--disable-mmap", action="store_true")
    switches.add_argument("--forge-memory-mode")
    options, _ = switches.parse_known_args(sys.argv[1:])
    if options.safetensors_pread and options.disable_mmap:
        parser.error("--safetensors-pread conflicts with --disable-mmap")
    if options.safetensors_pread and options.forge_memory_mode == "off":
        parser.error("--safetensors-pread conflicts with --forge-memory-mode off")
