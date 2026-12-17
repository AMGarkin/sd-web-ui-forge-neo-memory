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

### MOSS Image on Forge Neo

On 17 December 2026, all six loading modes produced identical pixels. **Auto selected staging** and finished in 20.61 seconds. **Disk used the least process RAM**, peaking at 5.74 GiB. Compared with Off, that was a 72% reduction in peak process RAM for 1.43 seconds of additional load and generation time. Disk streamed 75.70 GiB of weights across eight sampling steps.

The test ran on Windows with Forge Neo `69db0b8`, a GeForce RTX 4060 (8 GB VRAM), and 32 GB RAM. It used MOSS Image SFT BF16, the Qwen3.5 9B W4A8 GPTQ text encoder, and the full FLUX.2 VAE. Each run generated one 512 × 512 image with the prompt “A yellow lighthouse above a rocky coast at dawn”, seed 1701, eight Euler steps, the Simple scheduler, CFG 1, PyTorch attention, and a 2 GiB VRAM reserve.

| Loading mode | Peak process working set | Peak system commit | Peak device-wide GPU use | Load | Conditioning | Sampling | Decode | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Off (stock Forge) | 20.65 GiB | 53.19 GiB | 6.38 GiB | 1.77 s | 4.66 s | 18.24 s | 0.31 s | 24.99 s |
| Standard | 19.76 GiB | 52.82 GiB | 5.91 GiB | 2.10 s | 7.01 s | 15.56 s | 0.47 s | 25.15 s |
| Standard with pread | 17.64 GiB | 44.95 GiB | 6.49 GiB | 9.02 s | 2.79 s | 8.94 s | 0.39 s | 21.15 s |
| Auto (selected staging) | 11.16 GiB | 42.41 GiB | 5.91 GiB | 1.32 s | 4.07 s | 13.00 s | 1.97 s | 20.61 s |
| Staged | 11.42 GiB | 42.98 GiB | 5.91 GiB | 1.45 s | 4.71 s | 13.15 s | 1.96 s | 21.54 s |
| Disk | 5.74 GiB | 35.66 GiB | 5.91 GiB | 1.53 s | 3.84 s | 20.18 s | 0.62 s | 26.42 s |

Each mode ran once in a fresh process with the Windows file cache available at the time. Cache state and background activity can affect the timings. Total includes model loading and the entire generation request, including work outside the listed phases. Memory was sampled every 250 ms. The working set measures RAM resident in the Forge process. System commit and GPU use include other applications.

#### Recovery and workflow checks

Both recovery tests forced Auto to start with standard loading. After Forge read the diffusion checkpoint, a temporary CUDA memory limit on the benchmark process caused a real 256 MiB allocation to fail. A separate run injected a Python `MemoryError` at the same point to simulate host memory exhaustion. In each case, Forge cleaned up, retried once with staging, and reproduced the baseline image. A second generation in the same process after the CUDA failure also matched. These tests cover failures during model loading.

In separate Disk runs, applying a LoRA changed the image. Cancellation released the staged weights, and the next plain generation matched the original plain image. Image-to-image generation, reference-image conditioning, a 640 × 640 high-resolution pass, and switching to the INT8 ConvRot refiner also completed successfully. An earlier Disk run used a locally converted FP16 copy of the MOSS diffusion checkpoint.

### Earlier FLUX.2 Klein 9B comparison

The FLUX.2 and ComfyUI results below come from earlier runs with different models and software revisions. Compare loading modes within each benchmark.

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
