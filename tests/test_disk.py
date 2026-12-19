import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

import forge_memory
from forge_memory import disk, staging
from forge_memory.prefetch import Prefetch


class TransferTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_prefetch_order_and_fallback(self):
        """Check predictions, branch changes, independent copies and low-memory fallback."""
        device = torch.device("cuda", torch.cuda.current_device())
        slots = []
        for value in (1, 2, 3):
            weight = torch.nn.Parameter(torch.full((1024, 512), value, dtype=torch.float16, pin_memory=True),
                                        requires_grad=False)
            slots.append(NS(parameter=True, name="weight", module=NS(
                _parameters={"weight": weight}, parameters_manual_cast=True, weight_function=[]
            )))
        a, b, c = [slot.module._parameters["weight"] for slot in slots]
        stage = NS(slots=slots, model=NS(model_offload_buffer_memory=4 * 1024**2))
        prefetch = Prefetch(stage, device, NS)
        self.addCleanup(prefetch.close)
        for weight in (a, b, a):
            self.assertIsNone(prefetch.take(weight, None, device))
        self.assertIsNone(prefetch.take(b, torch.float32, device))
        result = prefetch.take(b, None, device)
        self.assertTrue(torch.equal(result.cpu(), b))
        result.zero_()
        self.assertTrue((b == 2).all())
        self.assertIsNone(prefetch.take(c, None, device))
        self.assertEqual(prefetch.hits, 1)
        pointers = [t.data_ptr() for t in prefetch.buffers]
        self.assertEqual(len(pointers), 2)
        for weight in (a, b, c) * 4:
            result = prefetch.take(weight, None, device)
            if result is not None:
                self.assertTrue(torch.equal(result.cpu(), weight))
        self.assertEqual([t.data_ptr() for t in prefetch.buffers], pointers)
        prefetch.close()
        self.assertFalse(prefetch.buffers)
        retry = Prefetch(stage, device, NS)
        self.addCleanup(retry.close)
        with patch("torch.empty", side_effect=torch.OutOfMemoryError):
            for weight in (a, b, a):
                self.assertIsNone(retry.take(weight, None, device))
        self.assertFalse(retry.weights)


class Patcher:
    load_device = torch.device("cuda")
    offload_device = torch.device("cpu")

    def __init__(self, model, size=0):
        """Create a minimal patcher with an optional cached model size."""
        self.model = model
        self.size = size
        self.patches = {}
        self.weight_wrapper_patches = {}

    def model_size(self):
        """Return the cached size or compute it from the model parameters."""
        if not self.size:
            self.size = sum(t.numel() * t.element_size() for t in self.model.parameters())
        return self.size

    def clone(self):
        """Clone the patcher while preserving the model and its size estimate."""
        return type(self)(self.model, self.model_size())

    def _load_list(self):
        """Return child modules in the positions expected by the Forge loader."""
        return [(0, 0, name, m) for name, m in self.model.named_children()]

    def model_patches_models(self):
        """Declare that this test patcher has no dependent models."""
        return []


class Linear(torch.nn.Linear):
    parameters_manual_cast = False
    weight_function = ()
    bias_function = ()

    def forward(self, x):
        """Apply the current weight functions before running the linear operation."""
        weight = self.weight
        for function in self.weight_function:
            weight = function(weight)
        return torch.nn.functional.linear(x, weight, self.bias)


class DiskTests(unittest.TestCase):
    def make_model(self, extra=False, bias_first=True):
        """Build a temporary checkpoint and install streaming on its eligible linear layer."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "layer.safetensors"
        save_file({"weight": torch.ones(1024, 2048, dtype=torch.float16),
                   "bias": torch.ones(1024, dtype=torch.float64)}, path)
        manifest = staging.FileWeights.inspect(path)
        layer = Linear(2048, 1024, device="meta", dtype=torch.float32)
        model = torch.nn.Sequential(layer)
        if extra:
            model.append(Linear(512, 512, bias=False, device="cpu", dtype=torch.float32))
        patcher = Patcher(model)
        records = [(layer, key, True, manifest.entries[key]) for key in ("weight", "bias")]
        build = NS(components={model: records})
        objects = NS(unet=patcher, clip=None, vae=None)
        with self.assertRaises(staging.UnsupportedStage):
            staging.bind_components(NS(unet=patcher, clip=NS(patcher=patcher), vae=None), build)
        stage, = staging.bind_components(objects, build)
        # Stage normally sorts by file offset. Exercise both checkpoint layouts.
        stage.slots.sort(key=lambda slot: slot.name, reverse=not bias_first)
        modules = {"backend.operations": NS(ForgeOperations=NS(Linear=Linear)),
                   "backend.patcher.base": NS(ModelPatcher=Patcher, LowVramPatch=Mock())}
        with patch.dict(sys.modules, modules):
            disk.install_disk(patcher)
        return patcher, stage

    def test_clones_and_cast_peak(self):
        """Check that clones subtract streamed bytes once and allow for temporary casts."""
        for extra in (False, True):
            patcher, stage = self.make_model(extra, bias_first=extra)
            self.assertTrue(patcher.model[0]._full_precision_mm)
            self.assertEqual(stage.disk.max_layer_bytes, 12 * 1024**2 + (4096 if extra else 0))
            for _ in range(3):
                self.assertEqual(patcher.model_size(), int(extra) * 1024**2)
                self.assertEqual(len(patcher._load_list()), int(extra))
                patcher = patcher.clone()
        self.assertEqual(Patcher(torch.nn.Linear(1, 1, bias=False, dtype=torch.float32)).model_size(), 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_stream_and_patch_restore(self):
        """Verify CUDA streaming, patch application and restoration of meta parameters."""
        patcher, stage = self.make_model()
        self.addCleanup(stage.disk.close)
        stage.disk.patcher = patcher
        layer = patcher.model[0]
        x = torch.ones(1, 2048, device="cuda")
        self.assertTrue((layer(x) == 2049).all())
        patcher.weight_wrapper_patches["0.weight"] = [lambda w: w * 2]
        self.assertTrue((layer(x) == 4097).all())
        self.assertTrue(layer.weight.is_meta and layer.bias.is_meta)
        self.assertFalse(layer.parameters_manual_cast)
        self.assertEqual(layer.weight_function, ())

    def test_moss_static_prompt_and_encoder_placement(self):
        """Check prompt cache keys and reuse encoder placement only for compatible requests."""
        clip = Patcher(torch.nn.Module())
        clip.patches_uuid = "first"
        memory = NS(load_models_gpu=Mock(), current_loaded_models=[NS(model=clip)])
        load = memory.load_models_gpu

        class Job:
            sd_model = NS(is_moss_image=True, ref_latents=[], ini_latent=None,
                          forge_objects=NS(clip=NS(patcher=clip)))
            enable_hr = False

            def cached_params(self, prompt, steps, hires=None, networks=None):
                """Return a minimal Forge cache key for a prompt and its network settings."""
                return ([prompt], steps, hires, networks)

            def setup_conds(self):
                """Exercise repeated loads, patch changes, forced loads and eviction in one pass."""
                memory.load_models_gpu([clip])
                memory.load_models_gpu([clip])
                clip.patches_uuid = "second"
                memory.load_models_gpu([clip])
                memory.load_models_gpu([clip], force_full_load=True)
                memory.current_loaded_models.clear()
                memory.load_models_gpu([clip])

        modules = Mock()
        modules.processing.StableDiffusionProcessing = Job
        modules.processing.StableDiffusionProcessingTxt2Img = Job
        modules.processing.forge_model_reload = modules.sd_models.forge_model_reload
        with patch.dict(sys.modules, {"modules": modules}), patch.object(staging, "supports", return_value=True):
            staging.install(None, Mock(memory_management=memory), NS(gpu_only=False), True)
        job = Job()
        job.setup_conds()
        self.assertEqual(load.call_count, 4)
        self.assertIsNone(staging.MOSS_CONDITIONING.get())
        self.assertEqual(job.cached_params("red", 15), job.cached_params("red", 25))
        for prompt in ("[red:blue:0.5]", "[red|blue]"):
            self.assertNotEqual(job.cached_params(prompt, 15), job.cached_params(prompt, 25))
        job.enable_hr = True
        self.assertNotEqual(job.cached_params("red", 15), job.cached_params("red", 25))
        job.enable_hr = False
        job.sd_model.forge_objects_original = NS(clip=job.sd_model.forge_objects.clip)
        def key(lora, other=0):
            """Build a cache key for a LoRA and an independent network setting."""
            return job.cached_params("red", 15, networks={"lora": [lora], "other": other})
        clean = key("one")
        self.assertEqual(clean, key("two"))
        self.assertNotEqual(clean, key("two", 1))
        clip.patches_uuid = "new"
        self.assertNotEqual(clean, key("one"))
        clip.patches["weight"] = object()
        self.assertNotEqual(key("one"), key("two"))
        clip.patches.clear()
        job.sd_model.forge_objects.clip = NS(patcher=clip.clone())
        self.assertNotEqual(key("one"), key("two"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_clean_encoder_restores_host_storage_and_rolls_back_failure(self):
        """Verify that unloading restores CPU storage and rolls back a failed swap."""
        model = torch.nn.Linear(4, 4, bias=False).requires_grad_(False)
        patcher = Patcher(model)
        patcher.backup = {}
        stage = staging.Stage("text encoder", patcher, [])
        stage.slots = [staging.Slot(model, "weight", True, None, model.weight.dtype)]
        for fail in (True, False):
            model.cpu()
            pointer = model.weight.data_ptr()
            stage.remember_host_parameters()
            model.cuda()
            gpu = model.weight
            def unload():
                """Check the restored CPU pointer and optionally simulate an unload failure."""
                self.assertEqual(model.weight.data_ptr(), pointer)
                if fail:
                    raise RuntimeError("unload")
                return True
            item = NS(model=patcher, model_unload=unload)
            if fail:
                with self.assertRaisesRegex(RuntimeError, "unload"):
                    stage.unload(item)
                self.assertIs(model.weight, gpu)
            else:
                self.assertTrue(stage.unload(item))
            self.assertFalse(stage.host_parameters)

    def test_positional_and_keyword_reservations(self):
        """Check streamed memory reservations for positional and keyword calls."""
        real_load = Mock()
        memory = NS(load_models_gpu=real_load)
        loader = Mock(memory_management=memory)
        modules = Mock()
        modules.processing.forge_model_reload = modules.sd_models.forge_model_reload
        with patch.dict(sys.modules, {"modules": modules}), patch.object(staging, "supports", return_value=True):
            manager = staging.install(None, loader, NS(gpu_only=False), True)
        patcher, stage = self.make_model()
        for call in (lambda: memory.load_models_gpu([patcher], 21, True, 10, True),
                     lambda: memory.load_models_gpu([patcher], memory_required=21, force_patch_weights=True,
                                                    minimum_memory_required=10, force_full_load=True)):
            call()
            peak = stage.disk.max_layer_bytes
            real_load.assert_called_with([patcher], memory_required=21 + peak, force_patch_weights=True,
                                         minimum_memory_required=10 + peak, force_full_load=True)
        self.assertEqual(manager.active, [stage])

    def test_cleanup_retries_without_masking_generation_error(self):
        """Preserve the generation error and retry cleanup after an unload failure."""
        patcher, stage = self.make_model()
        loaded = Mock(model=patcher)
        loaded.model_unload.side_effect = RuntimeError("unload")
        memory = Mock(current_loaded_models=[loaded])
        manager = staging.Staging(memory)
        other = Mock(devices=set())
        manager.active = [stage, other]
        manager.prefetch = Mock()
        manager.prefetch.close.side_effect = RuntimeError("prefetch")
        stage.disk.buffer = object()
        handle = stage.disk.stack.enter_context(stage.slots[0].source.path.open("rb"))
        with patch("torch.cuda.synchronize"), self.assertLogs("Forge Neo Memory", level="ERROR"):
            with self.assertRaisesRegex(ValueError, "generation"), manager.release_after():
                raise ValueError("generation")
        self.assertTrue(handle.closed)
        self.assertIsNone(stage.disk.buffer)
        other.evict.assert_called_once()
        loaded.model_unload.side_effect = None
        with patch("torch.cuda.synchronize"), patch.object(stage, "fill") as fill:
            manager.select([patcher])
            fill.assert_called_once()
        self.assertEqual(memory.current_loaded_models, [])

    def test_version_changes(self):
        """Detect both replacement of checkpoint contents and deletion of the file."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model"
            path.touch()
            files = staging.file_versions(path, None, {})
            self.assertFalse(staging.files_changed(files))
            path.write_bytes(b"new")
            self.assertTrue(staging.files_changed(files))
            path.unlink()
            self.assertTrue(staging.files_changed(files))

    def test_standard_skips_policy(self):
        """Verify that standard mode skips the staging compatibility checks."""
        loader = NS(__file__=__file__, forge_loader=Mock())
        modules = {"backend": NS(loader=loader, utils=NS()), "backend.args": NS(args=NS(disable_mmap=False)),
                   "backend.logging": NS(setup_logger=Mock()), "modules": NS(sd_models=NS()),
                   "modules.shared_cmd_options": NS(cmd_opts=NS(forge_memory_mode="standard", safetensors_pread=False))}
        with patch.dict(sys.modules, modules), patch("forge_memory.supports") as supports:
            with self.assertLogs("Forge Neo Memory", "INFO") as logs:
                forge_memory.install()
            supports.assert_not_called()
            self.assertIn("Mode=standard | policy=off", logs.output[0])
            self.assertIn("CUDA prefetch=off", logs.output[0])

    def test_optional_hook_fallback(self):
        """Leave Forge conditioning untouched when only encoder sharing is incompatible."""
        modules = Mock()
        modules.processing.forge_model_reload = modules.sd_models.forge_model_reload
        job = modules.processing.StableDiffusionProcessing
        setup = job.setup_conds
        with patch.dict(sys.modules, {"modules": modules}), patch.object(
            staging, "supports", side_effect=lambda root, feature, hooks: feature != "Encoder sharing"
        ):
            stage = staging.install(None, Mock(), NS(gpu_only=False), True)
        self.assertIs(job.setup_conds, setup)
        self.assertTrue(stage.disk_supported)
        self.assertFalse(stage.conditioning_supported)
