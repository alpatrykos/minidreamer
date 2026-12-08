"""Import and compatibility contracts, runnable without ML dependencies."""
import ast
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = {"minidreamer", "torch", "numpy", "gymnasium", "minigrid", "yaml", "pickle"}


def test_stdlib_import_and_unsafe_primitive_boundaries():
    for path in (ROOT / "src/cloudpack").rglob("*.py"):
        tree = ast.parse(path.read_text())
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for name in node.names:
                    root = name.name.split(".")[0]
                    assert root not in FORBIDDEN, (path, node.lineno)
                    assert root in sys.stdlib_module_names | {"cloudpack"}, (path, root)
                    aliases[name.asname or name.name] = name.name
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                assert root not in FORBIDDEN, (path, node.lineno)
                assert node.level or root in sys.stdlib_module_names | {"cloudpack"}
                for name in node.names:
                    aliases[name.asname or name.name] = f"{node.module}.{name.name}"
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            head, *tail = name.split(".")
            name = ".".join([aliases.get(head, head), *tail])
            assert name not in {"eval", "exec", "builtins.eval", "builtins.exec", "yaml.load"}
            assert not name.startswith("pickle.")
            if name in {"__import__", "builtins.__import__", "importlib.import_module"}:
                assert node.args and isinstance(node.args[0], ast.Constant)
                root = node.args[0].value.split(".")[0]
                assert root not in FORBIDDEN
                assert root in sys.stdlib_module_names | {"cloudpack"}


def test_fresh_import_blocks_ml_dependencies(tmp_path):
    code = '''
import sys
class BlockML:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'gymnasium', 'minigrid', 'minidreamer'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockML())
__import__(sys.argv[1])
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", code, "cloudpack"], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
