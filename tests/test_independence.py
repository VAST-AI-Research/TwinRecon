"""Reject private imports and references in distributable inference sources."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class IndependenceTests(unittest.TestCase):
    def test_no_private_modules_or_machine_paths(self):
        for path in (ROOT / "src").rglob("*.py"):
            source = path.read_text()
            self.assertNotIn("/" + "mnt" + "/" + "pfs" + "/", source, str(path))
            for node in ast.walk(ast.parse(source)):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                if isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules = [node.module or ""]
                for module in modules:
                    self.assertNotIn(module.split(".")[0], {"torchtitan", "shapediff", "benchmark_base", "wild"}, str(path))

    def test_no_source_symlinks(self):
        self.assertFalse([str(p) for p in (ROOT / "src").rglob("*") if p.is_symlink()])


if __name__ == "__main__":
    unittest.main()
