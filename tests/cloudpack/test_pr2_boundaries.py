import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2] / 'src' / 'cloudpack'


def test_strict_package_boundary():
    files = list(ROOT.rglob('*.py'))
    assert files
    forbidden = {'minidreamer', 'torch', 'numpy', 'yaml', 'pickle', '_pickle', 'shelve'}
    for path in files:
        tree = ast.parse(path.read_text(), feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not {n.name.split('.')[0] for n in node.names} & forbidden, path
            if isinstance(node, ast.ImportFrom):
                assert (node.module or '').split('.')[0] not in forbidden, path
                assert node.level <= len(path.relative_to(ROOT).parts), path
            if isinstance(node, ast.Call):
                assert not (isinstance(node.func, ast.Name) and node.func.id in {'eval', 'exec'}), path
                assert not (isinstance(node.func, ast.Attribute) and node.func.attr in {'eval', 'exec'}), path


def test_supervisor_standalone_imports():
    tree = ast.parse((ROOT / 'remote/supervisor.py').read_text(), feature_version=(3, 10))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            assert not (isinstance(node.func, ast.Name) and node.func.id in {'__import__', 'import_module'})
            assert not (isinstance(node.func, ast.Attribute) and node.func.attr in {'__import__', 'import_module'})
        if isinstance(node, ast.Import):
            assert all(n.name.split('.')[0] in sys.stdlib_module_names for n in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module.split('.')[0] in sys.stdlib_module_names
