![Forge Neo Memory](assets/forge-neo-memory.jpg)

Forge Neo Memory reduces peak system RAM use so you can generate images with models that might otherwise run out of memory while loading. It can load the text encoder, diffusion model, and VAE as each phase needs them, then release their weights to make room for the next phase.

If the diffusion model alone is too large for RAM, Forge Neo Memory can stream eligible layers from disk to a CUDA GPU during sampling. In [one benchmark](DOCUMENTATION.md), Disk mode cut peak process RAM by 72% to 5.74 GiB. The trade-off is that each sampling step can reread weights from disk.

**No startup arguments are required.** Auto mode checks available memory when you load a model and keeps Forge Neo's standard loading path when it estimates the model will fit.

## Install

### From the WebUI (recommended)

1. Open **Extensions → Install from URL**.
2. Paste `https://github.com/AMGarkin/sd-web-ui-forge-neo-memory.git` into **GitHub Repository URL**.
3. Leave **Branch Name** and **Local Folder Name** empty, then click **Install**.
4. Once installation finishes, restart Forge Neo.

### With Git

Open a terminal in the Forge Neo root directory and run

```sh
git clone https://github.com/AMGarkin/sd-web-ui-forge-neo-memory.git extensions/sd-web-ui-forge-neo-memory
```

Restart Forge Neo after cloning.

## Use

Select your checkpoint, text encoder, and VAE as usual and generate an image. The startup log shows which optimizations are available. When you load a model, the console reports which mode Auto selected and why.

When RAM permits, Auto can keep staged weights in memory between requests to avoid rereading them when you change a prompt or switch LoRAs.

## Optional startup arguments

To override Auto, add **one** of these modes to your Forge Neo startup arguments and restart. On Windows, add it to `COMMANDLINE_ARGS` in `webui-user.bat`.

| Argument | When to use it |
|---|---|
| `--forge-memory-mode auto` | Default. Let the extension choose standard, staged, or disk loading based on available memory and model compatibility. |
| `--forge-memory-mode staged` | Load compatible components as needed and release them between requests. Useful if you want to keep more RAM free after generation. |
| `--forge-memory-mode disk` | Stream eligible diffusion layers from disk on CUDA when even staged loading uses too much RAM. Sampling may take longer. |
| `--forge-memory-mode standard` | Use Forge Neo's usual loading behavior while keeping the optional Safetensors read setting available. |
| `--forge-memory-mode off` | Disable the extension for this launch, for example to compare memory use or troubleshoot a problem. |

If a model or Forge Neo version does not support a requested optimization, check the console for the fallback mode.

### Optional Safetensors setting

Most users can leave `--safetensors-pread` unset. Auto can select this reading method on Windows when the system is close to its commit limit (RAM plus page file) and enough physical RAM is free. The flag forces supported Safetensors reads through CPU buffers, which can increase RAM use or load time. Do not combine it with `--disable-mmap` or `--forge-memory-mode off`.

See the [documentation](DOCUMENTATION.md) for supported revisions, startup options, and benchmark results.

## Uninstall

Stop Forge Neo, remove any startup flags you added for this extension, and delete `extensions/sd-web-ui-forge-neo-memory`. Start Forge Neo again. If you chose a custom folder name during installation, use that name instead.

## Tests

From the extension directory, run `python -B -m unittest discover -s tests -p "test_*.py"` with Forge Neo's Python environment. Tests generate their own small fixtures. CUDA-specific tests are skipped when no CUDA device is available.
