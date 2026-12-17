import ast
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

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


if __name__ == "__main__":
    unittest.main()
