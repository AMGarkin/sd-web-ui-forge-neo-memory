import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import safetensors
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge_memory import PREAD, install_pread
from forge_memory.policy import Budget, GIB, allocation_error, install_policy, use_pread
from forge_memory.staging import Build, FileWeights, Stage, Staging, UnsupportedStage, byte_view, read_exact
from preload import preload


class RegistrationTests(unittest.TestCase):
    def test_clean_and_native_parser(self):
        """Check argument registration with and without native pread support."""
        for native in (False, True):
            parser = argparse.ArgumentParser()
            parser.add_argument("--disable-mmap", action="store_true")
            native_action = parser.add_argument("--safetensors-pread", action="store_true") if native else None
            with patch.object(sys, "argv", ["forge", "--safetensors-pread"]):
                preload(parser)
                self.assertTrue(parser.parse_args().safetensors_pread)
            if native:
                self.assertIs(parser._option_string_actions["--safetensors-pread"], native_action)
            self.assertEqual(parser.parse_args([]).forge_memory_mode, "auto")

    def test_conflict(self):
        """Verify that incompatible startup flags report a clear error."""
        for arguments in (["--disable-mmap"], ["--forge-memory-mode", "off"]):
            with (
                patch.object(sys, "argv", ["forge", "--safetensors-pread", *arguments]),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit),
            ):
                preload(argparse.ArgumentParser())
            self.assertIn("conflicts", stderr.getvalue())


class WeightsTests(unittest.TestCase):
    def test_embedding_storage_survives_reload(self):
        ops = SimpleNamespace(Embedding=torch.nn.Embedding, RMSNorm=torch.nn.RMSNorm)
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
            "backend.operations": SimpleNamespace(ForgeOperations=ops),
        }):
            path = Path(directory) / "embedding.sft"
            weight = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
            save_file({"weight": weight}, path)
            for preserve, modern in ((True, True), (False, True), (True, False)):
                model = torch.nn.Embedding(4, 4, device="meta", dtype=torch.float32)
                model.parameters_manual_cast = True
                if modern:
                    model.out_dtype = None
                build = Build({})
                build.register(model, FileWeights.inspect(path).placeholders(), (), None, None,
                               preserve_embedding_dtype=preserve)
                expected = torch.bfloat16 if modern and preserve else torch.float32
                self.assertEqual(getattr(model, "out_dtype", None), torch.float32 if modern and preserve else None)
                patcher = SimpleNamespace(model=model, load_device="cpu", offload_device="cpu")
                stage = Stage("text encoder", patcher, build.components[model])
                for _ in range(2):
                    self.assertTrue(model.weight.is_meta)
                    stage.fill()
                    torch.testing.assert_close(model.weight, weight.to(expected))
                    stage.evict()

    def test_diffusers_vae_projections_survive_reshape(self):
        """Check that attention matrices survive conversion to convolution kernels."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vae.safetensors"
            key = "encoder.mid_block.attentions.0.to_q.weight"
            weight = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            save_file({key: weight, "other.weight": weight.clone()}, path)
            state = FileWeights.inspect(path).placeholders()
            self.assertTrue(torch.equal(state[key].reshape(4, 4, 1, 1)[:, :, 0, 0], weight))
            self.assertTrue(state["other.weight"].is_meta)

    def test_patched_cache_requires_full_forge_restore(self):
        """Allow cached base weights only after Forge fully removes active patches."""
        cpu = torch.device("cpu")
        for unloaded, backup, uuid, lowvram, expected in (
            (True, {}, None, False, True),
            (False, {}, None, False, False),
            (True, {"weight": object()}, None, False, False),
            (True, {}, "old", False, False),
            (True, {}, None, True, False),
        ):
            with self.subTest(unloaded=unloaded, backup=backup, uuid=uuid, lowvram=lowvram):
                model = torch.nn.Module()
                model.current_weight_patches_uuid = "lora"
                model.model_lowvram = True
                patcher = SimpleNamespace(model=model, load_device=cpu, offload_device=cpu,
                                          patches={"weight": object()}, backup={})
                stage = Stage("diffusion model", patcher, [])
                stage.enable_cache({Path("model"): ()})

                def unload():
                    """Simulate the patcher state left by a complete or partial unload."""
                    model.current_weight_patches_uuid = uuid
                    model.model_lowvram = lowvram
                    patcher.backup = backup
                    return unloaded

                item = SimpleNamespace(model=patcher, model_unload=unload)
                manager = Staging(Mock(current_loaded_models=[item]))
                with patch.object(manager, "has_room", return_value=True):
                    manager.select([patcher])
                    manager.select([])
                    self.assertEqual(stage in manager.cached, expected)

    def test_cached_parameter_survives_inference_boundary(self):
        """Restore a frozen tensor subclass without detaching it again for the next prompt."""
        class PackedTensor(torch.Tensor):
            pass

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.sft"
            save_file({"weight": torch.ones(4, 4)}, path)
            source = FileWeights.inspect(path).entries["weight"]
            cpu = torch.device("cpu")
            model = torch.nn.Linear(4, 4, bias=False)
            patcher = SimpleNamespace(model=model, load_device=cpu, offload_device=cpu)
            stage = Stage("diffusion model", patcher, [(model, "weight", True, source)])
            stage.enable_cache({path: source.version})
            manager = Staging(Mock(current_loaded_models=[]))
            with patch.object(manager, "has_room", return_value=True):
                with torch.inference_mode(False):
                    cached = torch.nn.Parameter(model.weight.as_subclass(PackedTensor), requires_grad=False)
                    model.weight = cached
                    manager.active.append(stage)
                    manager.release(cache=True)
                self.assertTrue(model.weight.is_meta)
                with torch.inference_mode():
                    manager.select([patcher])
                    self.assertIs(model.weight, cached)

    def test_auto_reuses_cpu_weights_and_drops_them_under_pressure(self):
        """Test CPU weight reuse, memory pressure, cancellation and missing files."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            original = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            save_file({"weight": original}, path)
            source = FileWeights.inspect(path).entries["weight"]
            model = torch.nn.Linear(4, 4, bias=False, device="meta")
            cpu = torch.device("cpu")
            patcher = SimpleNamespace(model=model, load_device=cpu, offload_device=cpu)
            stage = Stage("text encoder", patcher, [(model, "weight", True, source)])
            stage.enable_cache({path: source.version})
            self.assertEqual(stage.host_bytes, 64)
            manager = Staging(Mock(current_loaded_models=[]))
            with patch("forge_memory.policy.memory_budget", return_value=Budget(8 * GIB, 8 * GIB)) as budget:
                manager.select([patcher])
                manager.select([])
                self.assertTrue(model.weight.is_meta)
                with patch("forge_memory.staging.read_exact", side_effect=AssertionError):
                    manager.select([patcher])
                    self.assertTrue(torch.equal(model.weight, original))
                for available in (None, Budget(GIB, None), Budget(8 * GIB, GIB)):
                    manager.select([])
                    self.assertIn(stage, manager.cached)
                    budget.return_value = available
                    manager.select([])
                    self.assertFalse(manager.cached)
                    budget.return_value = Budget(8 * GIB, 8 * GIB)
                    manager.select([patcher])
                manager.select([])
                manager.release()
                self.assertFalse(manager.cached)
                patcher.patches = {"weight": [object()]}
                manager.select([patcher])
                model.weight.zero_()
                manager.select([])
                self.assertFalse(manager.cached)
                patcher.patches.clear()
                manager.select([patcher])
                self.assertTrue(torch.equal(model.weight, original))
                with self.assertRaises(RuntimeError), manager.release_after():
                    manager.select([])
                    raise RuntimeError("cancelled")
                self.assertFalse(manager.cached)
                manager.select([patcher])
                manager.select([])
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    manager.select([patcher])
                self.assertFalse(manager.cached)

    def test_pread_and_manifest(self):
        """Check pread selection, metadata and byte ranges for both supported suffixes."""
        with tempfile.TemporaryDirectory() as directory:
            for suffix in ("safetensors", "sft"):
                path = Path(directory) / f"model.{suffix}"
                weight = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
                save_file({"weight": weight}, path, metadata={"test": "metadata"})
                real_safe_open = safetensors.safe_open
                calls = []

                def safe_open(filename, framework, device="cpu", *, backend=None):
                    """Record the backend argument and delegate to the real Safetensors reader."""
                    calls.append(backend)
                    return real_safe_open(filename, framework, device, **({"backend": backend} if backend else {}))

                def load_file(ckpt, *, return_metadata=False):
                    with utils.safetensors.safe_open(ckpt, "pt") as file:
                        tensor = file.get_tensor("weight")
                        tensor.untyped_storage()._forge_mmap = True
                        sd = {"weight": tensor}
                        return (sd, file.metadata()) if return_metadata else sd

                utils = SimpleNamespace(safetensors=SimpleNamespace(safe_open=safe_open), load_torch_file=load_file)
                loader = SimpleNamespace(load_torch_file=load_file)
                self.assertTrue(install_pread(utils, False, loader))
                mapped = utils.load_torch_file(path)["weight"]
                self.assertTrue(mapped.untyped_storage()._forge_mmap)
                token = PREAD.set(True)
                try:
                    state, metadata = loader.load_torch_file(path, return_metadata=True)
                    self.assertEqual(metadata, {"test": "metadata"})
                    self.assertTrue(torch.equal(state["weight"], weight))
                    self.assertFalse(hasattr(state["weight"].untyped_storage(), "_forge_mmap"))
                finally:
                    PREAD.reset(token)
                self.assertEqual(calls, [None, "pread"])
                info = FileWeights.inspect(path)
                block = info.entries["weight"]
                restored = torch.empty(block.shape, dtype=block.dtype)
                with path.open("rb", buffering=0) as file:
                    read_exact(file, block.offset, byte_view(restored))
                self.assertTrue(torch.equal(restored, weight))
                self.assertTrue(info.placeholders()["weight"].is_meta)

    def test_memory_classification(self):
        """Check memory budgets and distinguish allocation failures from invalid inputs."""
        self.assertTrue(use_pread(Budget(28 * GIB, 34 * GIB), 20 * GIB, 8 * GIB, 2 * GIB, True))
        self.assertFalse(use_pread(Budget(14 * GIB, 34 * GIB), 20 * GIB, 8 * GIB, 2 * GIB, True))
        self.assertTrue(allocation_error(torch.OutOfMemoryError("CUDA out of memory"), torch))
        self.assertFalse(allocation_error(RuntimeError("Invalid weight shape"), torch))
        self.assertFalse(allocation_error(FileNotFoundError("Missing encoder"), torch))

    def test_only_allocation_failures_retry_and_cleanup_precedes_inspection(self):
        """Verify that only allocation failures trigger a staged retry after cleanup."""
        memory = Mock()
        memory.current_loaded_models = []
        memory.extra_reserved_memory.return_value = GIB
        staged = Mock()
        marker = object()
        staged.build.return_value = marker

        def inspect_after_cleanup(_):
            """Confirm that Forge unloaded its models before inspecting the retry candidate."""
            self.assertTrue(memory.unload_all_models.called)
            return {"eligible": True}

        staged.inspect.side_effect = inspect_after_cleanup
        args = SimpleNamespace(force_fp32=False, fp32_unet=False, fp32_text_enc=False,
                               fp32_vae=False, disable_mmap=False)
        backend_args = SimpleNamespace(dynamic_args=SimpleNamespace(forge_unet_storage_dtype=None))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, {"backend.args": backend_args}),
            patch("forge_memory.policy.memory_budget", return_value=Budget(64 * GIB, 64 * GIB)),
            patch("forge_memory.staging.install", return_value=staged),
        ):
            model_path = Path(directory) / "model.safetensors"
            model_path.touch()
            eager = Mock(side_effect=MemoryError("allocation failed"))
            loader = SimpleNamespace(memory_management=memory, forge_loader=eager)
            host = SimpleNamespace(forge_loader=eager)
            install_policy(Path(directory), loader, host, args, "auto", False, False)
            self.assertIs(host.forge_loader(model_path), marker)
            eager.assert_called_once()
            staged.build.assert_called_once()
            self.assertFalse(PREAD.get())
            eager.side_effect = ValueError("invalid shape")
            with self.assertRaisesRegex(ValueError, "invalid shape"):
                host.forge_loader(model_path)
            staged.build.assert_called_once()

            # A layout rejected before the eager failure cannot benefit from retry.
            eager.side_effect = MemoryError("allocation failed")
            staged.inspect.side_effect = None
            staged.inspect.return_value = {"eligible": True}
            staged.build.side_effect = UnsupportedStage("changed layout")
            staged.reset_mock()
            staged.disk_supported = False
            with patch("forge_memory.policy.memory_budget", return_value=Budget(0, 0)):
                with self.assertRaisesRegex(MemoryError, "allocation failed"):
                    host.forge_loader(model_path)
            staged.inspect.assert_called_once()
            staged.build.assert_called_once()

    def test_quantization_metadata_is_outside_staging(self):
        """Reject quantization metadata without a usable layer description."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quantized.safetensors"
            save_file({"weight": torch.zeros(4, dtype=torch.bfloat16)}, path,
                      metadata={"_quantization_metadata": '{"layers": {}}'})
            with self.assertRaisesRegex(UnsupportedStage, "quantization metadata"):
                FileWeights.inspect(path)

    def test_bundled_plain_weights_and_mixed_file_formats(self):
        """Inspect mixed checkpoint formats and preserve the dtypes of bundled weights."""
        planner = Staging(None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bundle.safetensors"
            packed = Path(directory) / "packed.safetensors"
            values = {
                "diffusion.weight": torch.ones(3, dtype=torch.float16),
                "encoder.weight": torch.ones(4, dtype=torch.float8_e4m3fn),
                "vae.weight": torch.ones(5, dtype=torch.float32),
            }
            save_file(values, path)
            save_file(values, packed, metadata={"_quantization_metadata": '{"layers": {}}'})
            files = planner.inspect([packed, path, path.with_suffix(".gguf")])
            self.assertEqual(list(files), [path])
            with torch.inference_mode():
                placeholders = files[path].placeholders()
                self.assertEqual({name: value.dtype for name, value in placeholders.items()},
                                 {name: value.dtype for name, value in values.items()})
                self.assertFalse(any(value.is_inference() for value in placeholders.values()))

    def test_stages_can_share_a_request_and_keep_a_nested_dependency(self):
        """Keep shared components active across nested requests and release them at the end."""
        memory = Mock()
        memory.current_loaded_models = []
        planner = Staging(memory)
        patchers = []
        for name in ("encoder", "vision", "vae"):
            patcher = SimpleNamespace(model=torch.nn.Module(), load_device=torch.device("cpu"),
                                      offload_device=torch.device("cpu"))
            component = Stage(name, patcher, [])
            component.fill = Mock()
            component.evict = Mock()
            patchers.append(patcher)
        encoder, vision, vae = (planner.component(patcher) for patcher in patchers)
        planner.select(patchers[:2])
        self.assertEqual(planner.active, [encoder, vision])
        with planner.retain([encoder]):
            planner.select(patchers[2:])
            self.assertEqual(planner.active, [encoder, vae])
        planner.release()
        self.assertEqual(planner.active, [])
        for component in (encoder, vision, vae):
            component.fill.assert_called_once()
            component.evict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
