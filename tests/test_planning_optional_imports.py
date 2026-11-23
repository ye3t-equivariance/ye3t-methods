"""Ordinary and tagged catalogue planning do not load evaluation libraries."""

import os
import subprocess
import sys
from textwrap import dedent

import pytest


pytestmark = pytest.mark.fast


def test_config_preflight_and_available_labels_without_torch_or_triton(tmp_path):
    script = dedent("""
        import importlib.abc
        import sys

        class NoEvaluators(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (fullname.split(".")[0] in {"torch", "triton"} or
                        fullname in {"ye3t_methods.linear", "ye3t_methods.shell_linear",
                                     "ye3t_methods.atomistic"}):
                    raise AssertionError(f"Planning attempted to import {fullname}")

        sys.meta_path.insert(0, NoEvaluators())
        from ye3t import YE3TRepresentation, couplings
        from ye3t_methods.config import CataloguePreview, preset_config, resolve_basis_config

        def forbidden(*args, **kwargs):
            raise AssertionError("Strict planning entered the legacy count or constructor.")

        legacy_count = couplings.count
        couplings.compile = forbidden
        for kind in ("density", "tagged"):
            config = preset_config(kind, species=["Ni"], cutoff_A=4.5)
            basis = config["basis"]
            basis["catalogue"] = {
                "ranks": [4], "nmax_per_rank": {4: 1}, "lmax_per_rank": {4: 0},
                "source_block_partitions_by_rank": {4: [[4]]},
            }
            config["representation"].update(
                ranks=[4], uncoupled_factor_inputs={
                    "eta_max_per_rank": {4: 1}, "l_max_per_rank": {4: 0},
                })
            if kind == "tagged":
                basis["tensor_product"].update(source_profile="A", tag_counts_per_rank={4: [2]})
            resolution = resolve_basis_config(
                basis, YE3TRepresentation.from_config(config["representation"]), config["runtime"])
            preview = CataloguePreview(resolution)
            plan = preview.plan()
            type(plan).materialize = forbidden
            labels = type(plan).iter_labels
            try:
                couplings.count = forbidden
                type(plan).iter_labels = forbidden
                counts = preview.counts()
            finally:
                type(plan).iter_labels = labels
                couplings.count = legacy_count
            assert counts["label_allocations"] == 0, counts
            assert counts["coefficient_materialization_performed"] is False, counts
            assert counts["exact_total_per_center"] == 1, counts
            selected = tuple(plan.iter_labels(kind="independent_physical"))
            assert len(selected) == 1, selected
        assert not {"torch", "triton"}.intersection(sys.modules)
    """)
    environment = dict(os.environ, YE3T_CACHE_DIR=str(tmp_path), YE3T_CACHE_MODE="off")
    result = subprocess.run([sys.executable, "-B", "-c", script], env=environment,
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr


def test_existing_methods_public_exports_keep_their_objects():
    from importlib import import_module

    import ye3t_methods

    wildcard = {}
    exec("from ye3t_methods import *", wildcard)
    for name in ye3t_methods.__all__:
        value = getattr(ye3t_methods, name)
        assert wildcard[name] is value
        assert getattr(import_module(value.__module__), name) is value


def test_native_tagged_file_import_without_torch_or_triton(tmp_path):
    script = dedent("""
        import importlib.abc
        import sys

        class NoTensorEngines(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"torch", "triton"}:
                    raise AssertionError(f"Native file loading imported {fullname}")

        sys.meta_path.insert(0, NoTensorEngines())
        from ye3t_methods.atomistic.tagged_cauchy_native import _TaggedCauchyNativeRuntime
        assert _TaggedCauchyNativeRuntime.__module__ == "ye3t_methods.atomistic.tagged_cauchy_native"
        assert not {"torch", "triton"}.intersection(sys.modules)
    """)
    result = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path,
                            env=dict(os.environ), capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_atomistic_public_exports_keep_their_objects():
    from importlib import import_module

    import ye3t_methods.atomistic as atomistic

    wildcard = {}
    exec("from ye3t_methods.atomistic import *", wildcard)
    for name in atomistic.__all__:
        value = getattr(atomistic, name)
        assert wildcard[name] is value
        assert getattr(import_module(value.__module__), name) is value
    assert atomistic.ace_adapter is import_module("ye3t_methods.atomistic.ace_adapter")
