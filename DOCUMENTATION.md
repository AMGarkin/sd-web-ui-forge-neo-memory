# Forge Neo Memory documentation

## Compatibility

The extension targets the public Forge Neo `neo` branch. It checks the Python definitions it depends on at startup. Updates elsewhere in those files, formatting changes, comments, and docstring edits leave the hooks available. If a checked definition changes, the console identifies the affected feature and hook. A change to a disk streaming hook falls back to staging. A change to a required staging hook leaves Forge's standard loader available. Updates to private Forge internals used by the extension may still require an extension update. [Forge Neo revision `69db0b8`](https://github.com/Haoming02/sd-webui-forge-classic/commit/69db0b8f9409f5a62e85d7e324d38e6cfcb87c74)

Revision `223b937b` provides native BF16 text encoder selection. The `--safetensors-pread` option requires a Safetensors version with pread support when provided by the extension. Validation used Safetensors 0.8.0. When pread is unavailable, the extension logs a warning and Forge uses its default backend. [Forge Neo revision `223b937b`](https://github.com/Haoming02/sd-webui-forge-classic/commit/223b937b0d90a31d9c09e36dfa5e763610934631)

Staging uses the components identified by Forge's loader. It checks whether each component's weights can be reconstructed from their Safetensors offsets and attached to its Forge patcher. This applies to compatible weights in bundled checkpoints and separate model files, including FP16 and BF16. The UI preset selects the files and model settings. Loading eligibility follows the selected components.

Staged loading supports Forge's mixed-precision Safetensors layers, including tensor-wise INT8 and INT8 ConvRot, scaled FP8, MXFP8, NVFP4, ConvRot W4A4, and grouped W3A8, W4A8, W5A8, and W6A8. Forge builds the quantized layout using checkpoint metadata. The extension loads the original packed weights and scales when the component is needed. Packed layers are loaded at component granularity in disk mode too.

GGUF, Nunchaku, and GPTQ checkpoints use Forge's normal loader wherever Forge supports them. Compatible components of the same model can still be deferred. Model loaders that require tensor values during construction or expose a layout the extension cannot safely reconstruct fall back to Forge's standard loader.

## Startup options

| Argument | Behavior |
|---|---|
| `--forge-memory-mode auto` | Default. Use Forge's standard loader when the estimated load fits. Select staging under pressure when the files qualify. Use disk-backed diffusion if the diffusion stage is predicted to exceed the host budget. |
| `--forge-memory-mode standard` | Use Forge's eager component loading. The extension's pread flag remains available. |
| `--forge-memory-mode staged` | Request component-by-component loading with eligible files. |
| `--forge-memory-mode disk` | Request staging with disk-backed diffusion linear layers on CUDA. |
| `--forge-memory-mode off` | Disable the extension's runtime hooks for this launch. |
| `--safetensors-pread` | Extension flag that selects the Safetensors pread backend for Forge-managed `.safetensors` and `.sft` reads. |

`--safetensors-pread` conflicts with `--disable-mmap` and with mode `off`. Pread uses CPU buffers and can reduce Windows commit at the expense of physical RAM or load time. Staged and disk-backed components read their weights directly from validated Safetensors offsets. Other weights follow Forge's file loader.

## Loading and precision

Auto estimates eager memory use from the checkpoint and component sizes, a transient weight-copy allowance, a transfer reserve, and already loaded device weights that may be offloaded. On Windows it checks physical RAM and system commit separately. Commit includes the page file. The estimate is a heuristic and system memory can change during generation. Auto may select pread when the estimated commit cost of mapped files exceeds the available commit and pread fits both budgets. After a recognized allocation failure in a standard model load, Auto can clear the failed state and retry once with staging when the files qualify.

Forge Neo controls text encoder precision in every mode. On supported devices, revision `223b937b` preserves BF16 storage for supported BF16 encoders. Forge startup options such as `--fp16-text-enc` still control explicit precision overrides.

Staging holds the model structure, validated file offsets, and the weights Forge needs for the current phase. A request can keep several components active when they are needed together, such as a text encoder and VAE used for reference images. When a phase ends, the extension releases deferred weights that Forge no longer needs. Later requests can reload them. Model file versions and text encoder patch identity participate in conditioning cache invalidation.

Disk mode streams eligible Forge diffusion linear weights through one reusable **16 MiB** pinned host buffer, with one synchronous read in flight. It waits for the CUDA copy before refilling the buffer and applies Forge's active weight patches to the device copy. Other compatible components use staging. Repeated sampling steps can reread substantial data, so storage speed and the OS file cache affect sampling time.

Refiner jobs on a staged base model use Forge's full checkpoint reload so the refiner gets its own weight sources, including when Forge's experimental in-place state dict reload is enabled.

## Validation

The generalized loader was tested with FLUX.2 Klein 9B in staged and disk modes, and with MOSS Image in disk mode using its BF16 diffusion weights and a W4A8 text encoder. MOSS Image matched the standard loader's pixels. A locally converted FP16 copy of the MOSS diffusion checkpoint also completed generation in disk mode. Tests cover eligibility for bundled files and groups of components that need to stay active together.

On a clean checkout at `223b937b`, Forge selected BF16 for the Qwen3 8B text encoder without a precision flag. Both staged modes reproduced the pixel hash from the earlier comparison. The extension's pread option also passed startup and Safetensors read checks.

The benchmark used a clean checkout of the public Forge Neo `neo` branch at `22505e9e`, before Forge added native BF16 text encoder selection, and ComfyUI at `82994d9c`. Both ran on Windows with a GeForce RTX 4060 (8 GB VRAM) and 32 GB RAM. Each application used the same FLUX.2 Klein 9B diffusion model, Qwen3 8B text encoder, and full FLUX.2 VAE in BF16. The workload used a 512 × 512 image, eight Euler steps with the FLUX.2 schedule, CFG 1, the same prompt and seed, PyTorch attention, and a requested 2 GiB VRAM reserve.

| Loading mode | Peak process working set | Peak system commit | Peak device-wide GPU use | Load | Conditioning | Sampling | Decode | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock Forge Neo, BF16 | 24.40 GiB | 64.08 GiB | 5.63 GiB | 2.35 s | 29.36 s | 32.89 s | 2.41 s | 67.24 s |
| Forge Neo, pread and BF16 | 25.32 GiB | 56.06 GiB | 5.63 GiB | 40.94 s | 23.72 s | 54.92 s | 1.12 s | 120.78 s |
| Forge Neo, staged | 18.14 GiB | 46.23 GiB | 5.61 GiB | 1.01 s | 25.27 s | 25.88 s | 2.32 s | 54.78 s |
| Forge Neo, staged plus disk | 16.27 GiB | 44.19 GiB | 3.09 GiB | 1.10 s | 24.34 s | 33.43 s | 0.68 s | 59.81 s |
| ComfyUI, DynamicVRAM with `--disable-fast-disk` | 23.16 GiB | 49.65 GiB | 6.92 GiB | 0.23 s | 4.15 s | 31.61 s | 0.42 s | 36.41 s |
| ComfyUI, DynamicVRAM with `--fast-disk` | 14.62 GiB | 40.91 GiB | 6.91 GiB | 0.25 s | 3.94 s | 16.29 s | 0.41 s | 20.88 s |

Memory figures are sampled peaks. The commit limit was 63.20 GiB and grew to 70.01 GiB during the stock Forge run. Runs used the Windows file cache available at the time. The total includes model loading and generation, with deferred weight reads accounted for in the stages that request them. All Forge modes produced the same pixel hash. Both ComfyUI modes produced the same pixel hash as each other.

Staging reduced peak system commit by 9.83 GiB from Forge Neo with pread and BF16. Adding disk-backed loading cut another 2.05 GiB and finished within 3.28 GiB of ComfyUI with `--fast-disk`. Forge's disk mode streamed 135.25 GiB of diffusion weights, spending 15.76 seconds in file reads. Its text encoder still loads as a whole component during conditioning. ComfyUI reported disk-backed loading for the text encoder, diffusion model, and VAE.

A separate clean Forge Neo run used the extension's default Auto mode. It selected staging under memory pressure and reproduced the same image.

## License and references

The extension is licensed under the [GNU Affero General Public License, version 3](LICENSE). Forge Neo provides the model loader, component patchers, sampling, and weight-patching machinery. ComfyUI's DynamicVRAM and `fast_disk` implementation were architectural references for file offsets, bounded reads, and separating clean weights from active copies. [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic) · [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
