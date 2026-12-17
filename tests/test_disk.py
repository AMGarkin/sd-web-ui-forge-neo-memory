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


class Patcher:
    load_device = torch.device("cuda")
    offload_device = torch.device("cpu")

    def __init__(self, model, size=0):
        self.model = model
        self.size = size
        self.patches = {}
        self.weight_wrapper_patches = {}

    def model_size(self):
        if not self.size:
            self.size = sum(t.numel() * t.element_size() for t in self.model.parameters())
        return self.size

    def clone(self):
        return type(self)(self.model, self.model_size())

    def _load_list(self):
        return [(0, 0, name, m) for name, m in self.model.named_children()]

    def model_patches_models(self):
        return []


class Linear(torch.nn.Linear):
    parameters_manual_cast = False
    weight_function = ()
    bias_function = ()

    def forward(self, x):
        weight = self.weight
        for function in self.weight_function:
            weight = function(weight)
        return torch.nn.functional.linear(x, weight, self.bias)


class DiskTests(unittest.TestCase):
    def make_model(self, extra=False, bias_first=True):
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
        for extra in (False, True):
            patcher, stage = self.make_model(extra, bias_first=extra)
            self.assertEqual(stage.disk.max_layer_bytes, 12 * 1024**2 + (4096 if extra else 0))
            for _ in range(3):
                self.assertEqual(patcher.model_size(), int(extra) * 1024**2)
                self.assertEqual(len(patcher._load_list()), int(extra))
                patcher = patcher.clone()
        self.assertEqual(Patcher(torch.nn.Linear(1, 1, bias=False, dtype=torch.float32)).model_size(), 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_stream_and_patch_restore(self):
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

    def test_positional_and_keyword_reservations(self):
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
        patcher, stage = self.make_model()
        loaded = Mock(model=patcher)
        loaded.model_unload.side_effect = RuntimeError("unload")
        memory = Mock(current_loaded_models=[loaded])
        manager = staging.Staging(memory)
        other = Mock(devices=set())
        manager.active = [stage, other]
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
        loader = NS(__file__=__file__, forge_loader=Mock())
        modules = {"backend": NS(loader=loader, utils=NS()), "backend.args": NS(args=NS(disable_mmap=False)),
                   "backend.logging": NS(setup_logger=Mock()), "modules": NS(sd_models=NS()),
                   "modules.shared_cmd_options": NS(cmd_opts=NS(forge_memory_mode="standard", safetensors_pread=False))}
        with patch.dict(sys.modules, modules), patch("forge_memory.supports") as supports:
            forge_memory.install()
            supports.assert_not_called()
