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
from forge_memory.staging import FileWeights, Stage, Staging, UnsupportedStage, byte_view, read_exact
from preload import preload


class RegistrationTests(unittest.TestCase):
    def test_clean_and_native_parser(self):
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
        for arguments in (["--disable-mmap"], ["--forge-memory-mode", "off"]):
            with (
                patch.object(sys, "argv", ["forge", "--safetensors-pread", *arguments]),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit),
            ):
                preload(argparse.ArgumentParser())
            self.assertIn("conflicts", stderr.getvalue())


class WeightsTests(unittest.TestCase):
    def test_pread_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix in ("safetensors", "sft"):
                path = Path(directory) / f"model.{suffix}"
                weight = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
                save_file({"weight": weight}, path, metadata={"test": "metadata"})
                real_safe_open = safetensors.safe_open
                calls = []

                def safe_open(filename, framework, device="cpu", *, backend=None):
                    calls.append(backend)
                    return real_safe_open(filename, framework, device, **({"backend": backend} if backend else {}))

                utils = SimpleNamespace(safetensors=SimpleNamespace(safe_open=safe_open))
                self.assertTrue(install_pread(utils, False))
                with utils.safetensors.safe_open(path, "pt") as file:
                    self.assertTrue(torch.equal(file.get_tensor("weight"), weight))
                token = PREAD.set(True)
                try:
                    with utils.safetensors.safe_open(path, "pt") as file:
                        self.assertEqual(file.metadata(), {"test": "metadata"})
                        self.assertTrue(torch.equal(file.get_tensor("weight"), weight))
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
        self.assertTrue(use_pread(Budget(28 * GIB, 34 * GIB), 20 * GIB, 8 * GIB, 2 * GIB, True))
        self.assertFalse(use_pread(Budget(14 * GIB, 34 * GIB), 20 * GIB, 8 * GIB, 2 * GIB, True))
        self.assertTrue(allocation_error(torch.OutOfMemoryError("CUDA out of memory"), torch))
        self.assertFalse(allocation_error(RuntimeError("Invalid weight shape"), torch))
        self.assertFalse(allocation_error(FileNotFoundError("Missing encoder"), torch))

    def test_only_allocation_failures_retry_and_cleanup_precedes_inspection(self):
        memory = Mock()
        memory.current_loaded_models = []
        memory.extra_reserved_memory.return_value = GIB
        staged = Mock()
        marker = object()
        staged.build.return_value = marker

        def inspect_after_cleanup(_):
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
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quantized.safetensors"
            save_file({"weight": torch.zeros(4, dtype=torch.bfloat16)}, path,
                      metadata={"_quantization_metadata": '{"layers": {}}'})
            with self.assertRaisesRegex(UnsupportedStage, "quantization metadata"):
                FileWeights.inspect(path)

    def test_bundled_plain_weights_and_mixed_file_formats(self):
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
