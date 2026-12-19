import ast
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from forge_memory import check_compatibility as checker

from forge_memory.compatibility import _fingerprint, supports


class CompatibilityTests(unittest.TestCase):
    def test_only_selected_hook_changes_disable_the_feature(self):
        """Accept cosmetic and unrelated edits, and report changes to the required hook."""
        source = "class Patcher:\n    def load(self, device=None):\n        return device\n"
        names = "Patcher.load"
        hooks = (("patcher.py", names, _fingerprint(ast.parse(source), names)),)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "patcher.py"
            path.write_text(
                source.replace("        return device", '        """New documentation."""\n        return (device)')
                + "\n    def preview(self):\n        pass\n",
                encoding="utf-8",
            )
            self.assertTrue(supports(root, "Staging", hooks))

            for changed in (
                source.replace("return device", "return None"),
                source.replace("load(", "reload("),
                source.replace("device=None", "*, device=None"),
                "class Patcher:",
            ):
                with self.subTest(changed=changed), self.assertLogs("Forge Neo Memory", "WARNING") as logs:
                    path.write_text(changed, encoding="utf-8")
                    self.assertFalse(supports(root, "Staging", hooks))
                    self.assertIn("patcher.py (Patcher.load)", logs.output[0])

    def test_feature_boundaries(self):
        """Keep optional hooks independent while checking shared transfers in both paths."""
        names = {feature: {name for _, group, *_ in hooks for name in group.split()}
                 for feature, hooks in checker.FEATURES.items()}
        self.assertIn("get_weight_and_bias", names["Disk streaming"])
        self.assertNotIn("get_weight_and_bias", names["CUDA prefetch"])
        self.assertIn("weights_manual_cast", names["Disk streaming"] & names["CUDA prefetch"])
        self.assertNotIn("cast_to", names["Staging"] | names["Disk streaming"])
        self.assertTrue(names["Encoder sharing"].isdisjoint(names["Staging"]))

    def test_checker_reports_all_failures_without_importing_source(self):
        """Reject missing and changed definitions together without executing upstream code."""
        source = "raise RuntimeError()\ndef load(): return 1\n"
        hook = ("loader.py", "load", _fingerprint(ast.parse(source), "load"))
        with TemporaryDirectory() as directory, patch("builtins.print"):
            root = Path(directory)
            path = root / "loader.py"
            path.write_text(source, encoding="utf-8")
            with patch.object(checker, "FEATURES", {"First": (hook,)}):
                self.assertTrue(checker.check(root))
            path.write_text(source.replace("return 1", "return 2"), encoding="utf-8")
            missing = ("absent.py", *hook[1:])
            with patch.object(checker, "FEATURES", {"First": (hook,), "Second": (missing,)}), \
                    self.assertLogs("Forge Neo Memory", "WARNING") as logs:
                self.assertFalse(checker.check(root))
            self.assertEqual(len(logs.output), 2)


if __name__ == "__main__":
    unittest.main()
