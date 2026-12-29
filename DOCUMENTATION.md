# Forge Neo Memory documentation

## Compatibility

The extension targets the public Forge Neo `neo` branch. At startup it compares the Python definitions it uses with reviewed versions. Formatting, comments, docstrings and edits outside those definitions do not affect the comparison.

If a definition has changed, a second check compares its structure with reviewed code. A warning that says `Structural checks passed for this group` means the change passed this check. The extension accepts routine parameter and return annotation edits, simple logging changes, and wording changes in formatted log messages. It still checks expressions inside those messages because Forge sometimes changes model metadata there.

For image processing, the check also accepts additional option checks that narrow when Hires fix skips a reload, and extra settings appended to the prompt cache key. Both reload branches, the original cache fields, the order of calls and the cleanup code must still match.

[Forge Neo revision `137a0bb8`](https://github.com/Haoming02/sd-webui-forge-classic/commit/137a0bb8219515a187ccfdf4cdc807eaca16c832) introduced batched conditioning. The extension forwards the conditioning group unchanged and preserves Forge's cache key adjustment during batch preparation. The compatibility check verifies that `process_images_inner` accepts both the request and the group on this revision and a single request on earlier revisions.

During model reload and unload, the structural check accepts either order of `gc.collect()` and `memory_management.soft_empty_cache()`. Both calls must remain together at the end of the same cleanup block, without arguments, after Forge releases the model and resets its state. This covers [Forge Neo revision `ba4a6d03`](https://github.com/Haoming02/sd-webui-forge-classic/commit/ba4a6d033fd2671479e6b414fffd4cd94a33470c). Literal labels in `timer.record(...)` may change while the timing calls stay in place.

Other changes, including changes to weight transfers or model release order, still require review. The console identifies the affected feature and hook. If disk streaming fails its check, staging remains available. If staging fails, Forge can still use its standard loader. A structural match cannot guarantee runtime compatibility.

With [Forge Neo revision `16c5cef4`](https://github.com/Haoming02/sd-webui-forge-classic/commit/16c5cef4914049874cd9781d1606ecc5b44047da), staged loading follows Forge's embedding storage and output precision settings. The extension clears Forge's mmap marker on CPU buffers read with pread so that low-VRAM offloading can release those buffers.

The compatibility checks also cover the updated processing overrides in [Forge Neo revision `1619d0db`](https://github.com/Haoming02/sd-webui-forge-classic/commit/1619d0dbe0285df488db947b7f9f00345a9396e4) and the Hires fix model reload condition in [revision `9d428d48`](https://github.com/Haoming02/sd-webui-forge-classic/commit/9d428d4810a94ed57f4ddedc1b6d81926cf839d2).

### Startup diagnostics

The startup log lists the selected mode and the availability of the memory policy, Safetensors pread, staging, disk streaming, RAM cache, encoder sharing and CUDA prefetch. **Available** means the feature passed its startup checks. Actual use depends on the checkpoint, memory budget and request. **Off** covers incompatible hooks and disabled options. Look for an earlier warning naming the changed file and definitions. Mode `off` skips installation and diagnostics.

Encoder sharing has a separate check for `setup_conds`. If it fails, Forge handles conditioning normally. A change to `get_weight_and_bias` affects disk streaming alone. A change to `weights_manual_cast` affects both disk streaming and prefetch. All three optimizations require working staging hooks.

### Checking a Forge update

Run `python -m forge_memory.check_compatibility <forge-root>` from the extension directory with Python 3.13. The checker reads the source without importing Forge, reports all incompatible groups and exits with a nonzero status on failure. It checks each group independently, even when a prerequisite fails. It does not validate GPU behavior, installed packages or third-party modifications at runtime.

The **Forge Neo compatibility** GitHub Actions workflow checks the upstream `neo` branch on pushes, pull requests, manual runs and daily at 05:23 UTC. The log includes the upstream commit. A failed check calls for reviewing the changed definitions before accepting new fingerprints. The `structure:` entries in `forge_memory/compatibility.py` come from `_fingerprint(tree, names, structural=True)` on reviewed revisions. A single fingerprint can cover several revisions.

### Forge and Safetensors support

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

When Auto selects staging, it can keep unpatched CPU weights in RAM after Forge unloads a component from the GPU. A changed prompt still runs the text encoder. Look for `Reused text encoder weights from RAM` in the console. Auto checks available RAM and Windows commit at stage transitions and drops the cache if the next load would leave less than 3 GiB of headroom. It checks file versions before reuse and clears the cache on unload, model replacement or a generation error. This can leave several GiB of RAM occupied between requests. Use `--forge-memory-mode staged` for direct reads without this cache.

After LoRA use, Auto can reuse the base component once Forge reports a full unload, clears its weight backups and patch identifier, and exits low-VRAM patching. If any check fails, the next request reads fresh weights. Auto restores frozen parameters directly from RAM to avoid PyTorch version counter errors when reusing quantized weights across prompts. Forge applies the current LoRA to the base weights on load. Cached components skip a full Python garbage collection at the phase boundary. Device synchronization and allocator cleanup still run.

When Auto stages an unpatched text encoder or diffusion model on CUDA and has enough RAM, it keeps references to the original frozen CPU parameters. At unload, the extension can restore those parameters without copying their values back from the GPU. This keeps more host memory occupied during inference. Components with active patches or Forge weight backups use normal unloading.

When Auto stages a single unpatched diffusion model with `--pin-shared-memory` and at least two CUDA streams, it learns the order of eligible FP16 and BF16 linear weights during sampling. It copies the next pinned CPU matrix to VRAM while the GPU processes the current layer. Two reusable buffers together use at most 256 MiB and never exceed Forge's reported offload buffer allowance. This overlaps transfers with computation without reducing the number of bytes each layer needs. The log reports successful transfers as `Prefetched … diffusion weights`.

Unexpected layer requests use Forge's normal transfer path. A buffer allocation failure disables prefetch for that stage. Patched diffusion models, including those with LoRA, keep Forge's transfer order because prefetch can delay adapter transfers. Disk streaming uses a separate path.

For supported text-to-image models with static prompts, changing a diffusion-only LoRA can reuse Forge's prompt conditioning when the original unpatched text encoder is still active. The cache key still tracks the encoder patch identifier and other networks. A cloned or patched encoder retains the full network key. Persistent conditioning must be enabled to reuse results between jobs.

Disk mode streams eligible Forge diffusion linear weights through one reusable **16 MiB** pinned host buffer, with one synchronous read in flight. It waits for the CUDA copy before refilling the buffer and applies Forge's active weight patches to the device copy. Other compatible components use staging. Repeated sampling steps can reread substantial data, so storage speed and the OS file cache affect sampling time.

Refiner jobs on a staged base model use Forge's full checkpoint reload so the refiner gets its own weight sources, including when Forge's experimental in-place state dict reload is enabled.

## Validation

### CUDA streams and NVML with a quantized text encoder

The RTX 4060 test used Forge Neo `8b582a82` with a model-specific extension, Auto staging, CUDA streams, pinned memory, fast FP16, CK attention and NVML with the default VRAM reserve. ComfyUI used DynamicVRAM, fast disk and PyTorch attention. Both ran a BF16 diffusion model, a W4A8 text encoder, a full-size VAE, 512 × 512, eight ER SDE steps, SGM Uniform, CFG 1, seed 1701 and LoRA strength 0.8. Each cell represents one request in the same sequence, excluding initial model construction and PNG saving. ComfyUI reused conditioning for identical prompts with model-only LoRAs.

| Request | Previous Auto | Updated Auto | ComfyUI |
|---|---:|---:|---:|
| First image with LoRA A | 21.02 s | 19.49 s | 9.78 s |
| Change prompt | 10.02 s | 9.88 s | 7.36 s |
| Repeat | 7.31 s | 7.99 s | 5.22 s |
| Switch to LoRA B | 10.53 s | 8.02 s | 5.49 s |
| Restore LoRA A | 10.50 s | 8.20 s | 5.62 s |
| Remove LoRA and restore initial prompt | 8.11 s | 7.53 s | 5.97 s |

With dynamic placement, some Forge PNGs differed between runs even with matching conditioning hashes. A separate two-step comparison capped diffusion weight placement at 4,200 MiB. All four PNGs matched across versions for LoRA A, LoRA B, restored LoRA A and no LoRA. ComfyUI reported a cleanup exception during interpreter shutdown after all six outputs were saved.

### Compatibility with a model-specific extension

On Forge Neo `8b582a82`, the loader reshapes the small Diffusers VAE attention projections into 1×1 kernels. Staging reads those small matrices during construction so Forge can reshape them. In Disk mode, streamed linear layers use the eager input activation path so the layer's forward hook can supply the weight before the FP16 operation.

In the tested integration, positive and negative prompts can share a single encoder placement during conditioning. Forge still encodes distinct texts separately. With persistent conditioning enabled, ordinary text-to-image prompts can reuse their conditioning across step counts. Bracketed schedules, high-resolution passes and reference inputs keep Forge's step-sensitive key.

### Repeated prompts and LoRA changes

On 19 December 2026, Forge Neo `69db0b8` and ComfyUI `4cd0211e` ran six consecutive requests each on an RTX 4060 (8 GB) with 32 GB RAM. Both used a BF16 diffusion model, a 9B W4A8 text encoder and a full-size VAE, PyTorch attention, a 2 GiB VRAM reserve, 512 × 512, seed 1701, CFG 1, eight ER SDE steps and SGM Uniform. Both LoRAs used strength 0.8. The prompt changed from “A yellow lighthouse above a rocky coast at dawn” to “A red lighthouse above a rocky coast at dawn”.

| Request in order | Auto before LoRA cache reuse | Auto with LoRA cache reuse | ComfyUI DynamicVRAM |
|---|---:|---:|---:|
| Yellow, first request without LoRA | 18.39 s | 18.80 s | 8.78 s |
| Yellow, enable LoRA A | 15.23 s | 14.03 s | 8.28 s |
| Red, keep LoRA A | 17.93 s | 12.43 s | 7.41 s |
| Red, switch to LoRA B | 17.86 s | 12.28 s | 7.02 s |
| Red, restore LoRA A | 19.51 s | 12.66 s | 7.36 s |
| Yellow, remove LoRA | 15.96 s | 11.01 s | 6.25 s |

These are individual measurements. Timings exclude initial model construction and PNG saving. Forge ran its image processing pipeline. ComfyUI ran the equivalent nodes directly with fast disk enabled and encoded each prompt again. The baseline already reused unpatched components. All six Forge PNG hashes matched their baseline counterparts. Each application reproduced its own earlier output after restoring LoRA A and after removing it. The two applications produced different images.

Separate runs of the first three requests tested Forge's transfer options. With the red prompt and LoRA A, `--cuda-stream 2` took 11.21 s, `--pin-shared-memory` took 12.87 s and both together took 11.38 s. The two runs with CUDA streams produced identical PNGs to each other. Both differed from the default for the LoRA images. Forge reported 131 low-VRAM patches with streams and 128 without. The extension leaves these options under user control.

### Loading modes with a quantized text encoder

On 17 December 2026, all six loading modes produced identical pixels. **Auto selected staging** and finished in 20.61 seconds. **Disk used the least process RAM**, peaking at 5.74 GiB. Compared with Off, that was a 72% reduction in peak process RAM for 1.43 seconds of additional load and generation time. Disk streamed 75.70 GiB of weights across eight sampling steps.

The test ran on Windows with Forge Neo `69db0b8`, a GeForce RTX 4060 (8 GB VRAM), and 32 GB RAM. It used a BF16 diffusion model, a 9B W4A8 text encoder and a full-size VAE. Each run generated one 512 × 512 image with the prompt “A yellow lighthouse above a rocky coast at dawn”, seed 1701, eight Euler steps, the Simple scheduler, CFG 1, PyTorch attention, and a 2 GiB VRAM reserve.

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

In separate Disk runs, applying a LoRA changed the image. Cancellation released the staged weights, and the next plain generation matched the original plain image. Image-to-image generation, reference-image conditioning, a 640 × 640 high-resolution pass, and switching to the INT8 ConvRot refiner also completed successfully. An earlier Disk run used an FP16 conversion of the diffusion checkpoint.

### Earlier comparison with a 9B diffusion model

The Forge Neo and ComfyUI results below come from earlier runs with different models and software revisions. Compare loading modes within each benchmark.

On a clean checkout at `223b937b`, Forge selected BF16 for the 8B text encoder without a precision flag. Both staged modes reproduced the pixel hash from the earlier comparison. The extension's pread option also passed startup and Safetensors read checks.

The benchmark used a clean checkout of the public Forge Neo `neo` branch at `22505e9e`, before Forge added native BF16 text encoder selection, and ComfyUI at `82994d9c`. Both ran on Windows with a GeForce RTX 4060 (8 GB VRAM) and 32 GB RAM. Each application used the same 9B diffusion model, 8B text encoder, and full-size VAE in BF16. The workload used a 512 × 512 image, eight Euler steps with the model-specific schedule, CFG 1, the same prompt and seed, PyTorch attention, and a requested 2 GiB VRAM reserve.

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
