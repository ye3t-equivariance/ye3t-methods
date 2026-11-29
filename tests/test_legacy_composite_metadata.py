"""Older promoted composites keep their counts in the verified manifest."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from ye3t_methods import LinearModel


@pytest.mark.parametrize("change", ("known", "unknown_schema", "wrong_model", "partial", "total"))
def test_promoted_composite_manifest_count_metadata(tmp_path, monkeypatch, change):
    import ye3t.couplings

    source = (Path(__file__).resolve().parents[1] / "examples/publication"
              / "cost_comparison/lammps/Ni/models/ye3t_tagged_127")
    manifest = json.loads((source / "model_manifest.json").read_text())
    for artifact in manifest["artifacts"]:
        shutil.copyfile(source / artifact["path"], tmp_path / artifact["path"])
    target = tmp_path / "model.ye3t.json"
    composite = json.loads(target.read_text())
    composite["metadata"] = {
        "schema": "ye3t_cost_comparison_promoted_composite_v1",
        "system": manifest["system"], "model": manifest["model"]["name"],
        "fit_is_joint": True,
    }
    if change == "unknown_schema":
        composite["metadata"]["schema"] = "unknown"
    elif change == "wrong_model":
        composite["metadata"]["model"] = "another_model"
    elif change == "partial":
        composite["metadata"]["feature_count"] = 127
    elif change == "total":
        manifest["model"]["feature_count"] += 1
    body = {key: value for key, value in composite.items() if key != "self_hash"}
    composite["self_hash"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode()).hexdigest()
    target.write_text(json.dumps(composite))
    for artifact in manifest["artifacts"]:
        if artifact["path"] == target.name:
            payload = target.read_bytes()
            artifact.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    # Keep the unrelated optional execution-portfolio record consistent with
    # the temporary composite identity; its numerical program is unchanged.
    if (tmp_path / "portfolio_upgrade.json").is_file():
        sidecar = tmp_path / "portfolio_upgrade.json"
        upgrade = json.loads(sidecar.read_text())
        upgrade["composite_self_hash"] = composite["self_hash"]
        sidecar.write_text(json.dumps(upgrade))
        for artifact in manifest["artifacts"]:
            if artifact["path"] == sidecar.name:
                payload = sidecar.read_bytes()
                artifact.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    (tmp_path / "model_manifest.json").write_text(json.dumps(manifest))

    def forbidden(*args, **kwargs):
        pytest.fail("Reading saved counts constructed new coupling coefficients")

    monkeypatch.setattr(ye3t.couplings, "compile", forbidden)
    if change == "known":
        model = LinearModel.read(target)
        assert model.basis.resolved["feature_count"] == 127
        assert model.basis.source == "legacy_composite"
    else:
        pattern = "metadata schema" if change in {"unknown_schema", "wrong_model"} else "feature counts differ"
        with pytest.raises(ValueError, match=pattern):
            LinearModel.read(target)
