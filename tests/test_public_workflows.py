"""Exercise the same public commands as a fresh checkout, using temporary outputs."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from core import config
from core.runner import _should_run, _toposort
from core.target import validate_id

ROOT = Path(__file__).resolve().parents[1]


def campaign(tmp_path, workflow, target, *flags):
    return subprocess.run(
        [sys.executable, str(ROOT / "bin" / "campaign.py"),
         "--target", f"targets/{target}.yaml",
         "--pipeline", f"pipelines/{workflow}.yaml", *flags],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )


@pytest.mark.parametrize("workflow,target", [
    ("binder_rfdiffusion", "example_generic"),
    ("binder_boltzgen", "example_generic"),
    ("binder_panel", "example_panel_crossreactive"),
])
def test_mock_cli(tmp_path, workflow, target):
    args = (tmp_path, workflow, target, "--run-id", "demo")
    result = campaign(*args)
    assert result.returncode == 0, result.stderr
    run = tmp_path / "outputs" / "runs" / "demo"
    summary = json.loads((run / "campaign.json").read_text())
    assert summary["profile"] == "mock"
    assert summary["steps"][-1] == "report"
    assert (run / "report" / "report.md").is_file()
    report = run / "report" / "report.json"
    assert isinstance(json.loads(report.read_text()), list)
    if workflow == "binder_panel":
        assert (run / "panel_gate" / "panel_verdicts.json").is_file()
    assert campaign(*args).returncode != 0
    before = report.stat().st_mtime_ns
    resumed = campaign(*args, "--resume")
    assert resumed.returncode == 0, resumed.stderr
    assert report.stat().st_mtime_ns == before
    assert "report" in json.loads((run / "campaign.json").read_text())["skipped"]


def test_preview_and_missing_run(tmp_path):
    args = (tmp_path, "binder_rfdiffusion", "example_generic")
    preview = campaign(*args, "--dry-run")
    assert preview.returncode == 0, preview.stderr
    assert "[hotspots] skipped" in preview.stdout
    assert campaign(*args, "--resume").returncode != 0
    assert campaign(*args, "--resume", "--run-id", "missing").returncode != 0
    assert not (tmp_path / "outputs").exists()


def test_override_is_optional_and_recursive(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    base = {"demo": {"a": 1, "b": [2]}}
    (tmp_path / "sample.yaml").write_text(yaml.safe_dump(base))
    override = tmp_path / "sample.local.yaml"
    override.write_text(yaml.safe_dump({"demo": {"b": [3]}}))
    assert config.load_config("sample") == {"demo": {"a": 1, "b": [3]}}
    assert config.load_config("sample", local=False) == base
    override.write_text("[]")
    with pytest.raises(ValueError, match="mapping"):
        config.load_config("sample")


def test_public_templates_do_not_define_deployment_settings():
    images = config.load_config("containers", local=False)
    assert images and all(entry == {"sif": None} for entry in images.values())
    assert config.load_config("profiles", local=False) == {
        mode: {"executor": mode} for mode in ("local", "slurm", "mock")
    }


@pytest.mark.parametrize("bad", ["", ".", "..", "../other", "x/y", "x y", 5])
def test_id_is_one_component(bad):
    with pytest.raises(ValueError):
        validate_id(bad, "run")


def test_invalid_workflows_stop_early():
    step = {"id": "test", "skill": "analysis"}
    with pytest.raises(ValueError, match="duplicate"):
        _toposort([step, step])
    with pytest.raises(ValueError, match="unknown"):
        _toposort([{**step, "after": "missing"}])
    with pytest.raises(ValueError, match="cycle"):
        _toposort([{**step, "after": "test"}])
    with pytest.raises(ValueError, match="condition"):
        _should_run({**step, "when": "unknown_flag"}, {}, {})
    assert not _should_run({**step, "when": False}, {}, {})
