def test_stable_public_import_is_available():
    from pathlib import Path

    import ye3t_methods
    import ye3t_methods.atomistic

    assert ye3t_methods.YE3TDescriptors is not None
    assert Path(ye3t_methods.atomistic.__file__).resolve().parents[2] == (
        Path(ye3t_methods.__file__).resolve().parents[1]
    )
    package = Path(ye3t_methods.atomistic.__file__).parent
    assert not (package / "ml").exists()
    assert not (package / "nn").exists()
    assert not (package / "phi_graph.py").exists()


def test_methods_owns_canonical_ace_without_historical_alias():
    import sys
    from pathlib import Path

    import ye3t_methods
    from ye3t_methods.ace.linear_ace import LinearACEScalarModelBundle

    package = Path(ye3t_methods.__file__).resolve().parent
    assert LinearACEScalarModelBundle.__module__ == "ye3t_methods.ace.linear_ace"
    assert ye3t_methods.LinearACEScalarModelBundle is LinearACEScalarModelBundle
    if (package.parent / "pyproject.toml").is_file():
        assert not (package.parent / "ye3t_ace" / "__init__.py").is_file()
    assert all(not name.startswith("ye3t_methods.atomistic.ace.") for name in sys.modules)

def test_separate_ace_provider_survives_historical_methods_reader(tmp_path):
    import importlib.util
    import os
    from pathlib import Path
    import subprocess
    import sys
    from textwrap import dedent
    from zipfile import ZipFile

    import pytest
    import torch
    from ye3t_methods.ace.linear_ace import LinearACEScalarModelBundle

    root = Path(__file__).resolve().parents[1]
    ace_source = root.parent / "ye3t-ace"
    if not (ace_source / "ye3t_ace" / "__init__.py").is_file():
        if importlib.util.find_spec("ye3t_ace") is None:
            pytest.skip("Cross-distribution check requires the separate ye3t-ace distribution.")
    original = tmp_path / "new.pt"
    historical = tmp_path / "old.pt"
    torch.save(LinearACEScalarModelBundle, original)
    with ZipFile(original) as source, ZipFile(historical, "w") as destination:
        for entry in source.infolist():
            data = source.read(entry)
            if entry.filename.endswith("/data.pkl"):
                name = b"cye3t_methods.ace.linear_ace\nLinearACEScalarModelBundle\n"
                assert data.count(name) == 1
                data = data.replace(name, b"cye3t_ace.ace.linear_ace\nLinearACEScalarModelBundle\n")
            destination.writestr(entry, data)
    program = dedent("""
        import pathlib
        import sys

        import ye3t_methods
        from ye3t_methods.ace.linear_ace import LinearACEScalarModelBundle
        from ye3t_methods._saved_model_compat import load_saved_model

        assert "ye3t_ace" not in sys.modules
        if sys.argv[2] == "before":
            import ye3t_ace
            original = ye3t_ace
        finders = tuple(sys.meta_path)
        assert load_saved_model(sys.argv[1]) is LinearACEScalarModelBundle
        assert tuple(sys.meta_path) == finders
        if sys.argv[2] == "after":
            assert "ye3t_ace" not in sys.modules
            import ye3t_ace
            original = ye3t_ace
        assert sys.modules["ye3t_ace"] is original
        assert pathlib.Path(ye3t_ace.__file__).parent.name == "ye3t_ace"
        assert pathlib.Path(ye3t_methods.__file__).parent.name == "ye3t_methods"
        from ye3t_ace.linear_ace import LinearACEScalarModelBundle as ExperimentalBundle
        assert ExperimentalBundle is not LinearACEScalarModelBundle
    """)
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join((
        str(root), str(ace_source), os.environ.get("PYTHONPATH", ""))))
    for order in ("before", "after"):
        result = subprocess.run([sys.executable, "-B", "-c", program, str(historical), order],
                                cwd=tmp_path, env=environment, capture_output=True,
                                text=True, timeout=45)
        assert result.returncode == 0, result.stdout + result.stderr


def test_base_import_does_not_require_optional_extras(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    current_root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join((str(current_root),
                                                  environment.get("PYTHONPATH", "")))
    program = (
        "import sys\n"
        "class BlockExtras:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.', 1)[0] in "
        "{'sklearn', 'matscipy', 'matplotlib', 'psutil'}:\n"
        "            raise ModuleNotFoundError(fullname)\n"
        "sys.meta_path.insert(0, BlockExtras())\n"
        "from ye3t_methods import Basis, LinearModel\n"
        "print(Basis.__name__, LinearModel.__name__)\n"
    )
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path,
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Basis LinearModel"


def test_maintained_modules_have_no_historical_imports():
    import ast
    from pathlib import Path

    package = Path(__file__).resolve().parents[1] / "ye3t_methods"
    historical = []
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and (
                node.module or ""
            ).startswith("ye3t_ace"):
                historical.append((path, node.lineno))
            if isinstance(node, ast.Import):
                historical.extend(
                    (path, node.lineno) for alias in node.names
                    if alias.name.startswith("ye3t_ace")
                )
    assert not historical
