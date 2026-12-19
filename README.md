# Forge Neo Memory

Forge Neo Memory helps larger models run with the checkpoints, text encoders, and VAEs you already use. Auto mode checks the system memory budget before loading. It can defer compatible model components and stream eligible diffusion layers on CUDA to reduce peak memory.

## Install

Copy this folder into Forge Neo's `extensions` directory as `sd-webui-forge-neo-memory`, then restart Forge Neo. For a Git-hosted copy, use **Extensions → Install from URL** with the repository URL, then restart.

## Use

Select your checkpoint, text encoder, and VAE in Forge Neo as usual. Auto mode runs by default and logs its decision in the console. After installing the extension, add `--safetensors-pread` to your Forge Neo startup arguments to explicitly select the Safetensors pread backend.

See the [documentation](DOCUMENTATION.md) for supported revisions, startup options, and benchmark results.

## Uninstall

Stop Forge Neo, remove this extension's startup flags, and delete the `extensions/sd-webui-forge-neo-memory` folder. Start Forge Neo again. To temporarily disable the extension, remove its startup flags, uncheck it in **Extensions → Installed**, then apply and restart Forge Neo.

## Tests

From the extension directory, run `python -B -m unittest discover -s tests -p "test_*.py"` with Forge Neo's Python environment. Tests generate their own small fixtures. CUDA-specific tests are skipped when no CUDA device is available.
