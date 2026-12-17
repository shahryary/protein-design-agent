#!/usr/bin/env python3
"""End-to-end exercise of both binder paths on the mock executor (no GPU).

Run:  python3 tests/test_binder_pipeline_mock.py

Design note: this test reads every gate expression OUT of the pipeline YAML and
re-applies it to that step's survivors, rather than hardcoding thresholds. The
inherited version hardcoded `ipsae > 0.7` while the pipeline said `> 0.1`; the
suite failed and told you nothing about the pipeline. A test that restates a
constant only checks that someone updated two files at once.
"""
from __future__ import annotations
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml                                        # noqa: E402
from core.executors import MockExecutor            # noqa: E402
from core.runner import run_pipeline               # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Absolute: core.target rejects a relative pdb path, because a relative path resolves on
# the host but not inside the container (see the note in core/target.py _validate).
TARGET = {"name": "test", "target_pdb": "/tmp/target.pdb", "target_chain": "A",
          "binder_chain": "B", "region": "21-55",
          "hotspots": [24, 28, 32], "binder_len": [60, 120]}

# Validation tail shared by both front-ends.
TAIL = ["predict_complex", "pymol_triage", "complex_gate",
        "refold_boltz", "score", "gate", "report"]


def _gates(pipeline_path: str) -> dict:
    """Every analysis step that gates, keyed by step id -> the step dict."""
    spec = yaml.safe_load(open(pipeline_path))
    return {s["id"]: s for s in spec["steps"]
            if s.get("skill") == "analysis" and ("filter" in s or "top_n" in s)}


def _check_gate(run_dir: str, sid: str, step: dict) -> str:
    """Re-apply the pipeline's own gate expression to that step's survivors."""
    path = os.path.join(run_dir, sid, "metrics.json")
    assert os.path.exists(path), f"gate '{sid}' wrote no metrics.json"
    kept = json.load(open(path))
    expr = step.get("filter")
    if expr:
        for r in kept:
            assert eval(expr, {"__builtins__": {}}, dict(r)), (
                f"gate '{sid}' kept a design violating its own filter "
                f"({expr!r}): {r}")
    if "top_n" in step:
        assert len(kept) <= int(step["top_n"]), (
            f"gate '{sid}' kept {len(kept)} > top_n={step['top_n']}")
    return f"{sid}: {len(kept)} kept" + (f" (filter: {expr})" if expr else "")


def _run(pipeline_file: str, steps: list[str], target=TARGET, find_hotspots=False):
    pipeline = os.path.join(ROOT, "pipelines", pipeline_file)
    with tempfile.TemporaryDirectory() as tmp:
        info = run_pipeline(pipeline, MockExecutor(n_designs=24, seed=2), target=target,
                            runs_dir=os.path.join(tmp, "runs"),
                            find_hotspots=find_hotspots)
        for s in steps:
            assert s in info["steps"], f"missing step {s}"
            assert os.path.exists(
                os.path.join(info["run_dir"], s, "_manifest.json")), \
                f"step {s} wrote no provenance manifest"

        notes = [_check_gate(info["run_dir"], sid, step)
                 for sid, step in _gates(pipeline).items()
                 if sid in info["steps"]]

        report = json.load(open(os.path.join(info["run_dir"], "report", "report.json")))
        ip = [r["ipsae"] for r in report if "ipsae" in r]
        assert ip == sorted(ip, reverse=True), "report is not ranked by descending ipSAE"
        return info, notes


def test_rfdiffusion_path_hotspots_given():
    info, notes = _run("binder_rfdiffusion.yaml",
                       ["backbones", "pilot_filter", "sequences",
                        "fold_monomer", "monomer_gate"] + TAIL)
    assert "hotspots" in info["skipped"], \
        "hotspot_finder must be skipped when the spec already lists hotspots"
    assert "hotspots" not in info["steps"]
    assert info["steps"] and notes


def test_boltzgen_path_hotspots_given():
    info, notes = _run("binder_boltzgen.yaml", ["design"] + TAIL)
    assert "hotspots" in info["skipped"]
    assert info["steps"] and notes


def test_hotspot_discovery_runs_when_absent():
    target = {k: v for k, v in TARGET.items() if k != "hotspots"}
    target["hotspot_method"] = "predict"
    info, notes = _run("binder_rfdiffusion.yaml",
                       ["hotspots", "backbones", "pilot_filter"], target=target)
    assert "hotspots" in info["steps"], \
        "hotspot_finder must run when the spec has no hotspots"
    assert info["steps"] and notes


PANEL_TARGET = {
    "name": "panel_test", "binder_chain": "B", "binder_len": [60, 90],
    "design_against": "human",
    "panel": {
        "human":   {"role": "positive", "pdb": "/t/h.pdb", "chain": "A",
                    "region": "21-105", "hotspots": [44, 48]},
        "cyno":    {"role": "positive", "pdb": "/t/c.pdb", "chain": "A",
                    "region": "21-105", "hotspots": [44, 48]},
        "paralog": {"role": "negative", "pdb": "/t/p.pdb", "chain": "A"},
    },
}


def test_panel_pipeline_counter_screens():
    """The panel pipeline must fan out over members and gate on the aggregate."""
    pipeline = os.path.join(ROOT, "pipelines", "binder_panel.yaml")
    with tempfile.TemporaryDirectory() as tmp:
        info = run_pipeline(pipeline, MockExecutor(n_designs=24, seed=5),
                            target=PANEL_TARGET, runs_dir=os.path.join(tmp, "runs"))
        assert "panel_gate" in info["steps"]

        # every member must have been predicted and triaged separately
        for step in ("predict_complex", "pymol_triage"):
            d = os.path.join(info["run_dir"], step)
            subs = {x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))}
            assert subs >= {"human", "cyno", "paralog"}, f"{step} subdirs: {sorted(subs)}"

        verdicts = json.load(open(os.path.join(
            info["run_dir"], "panel_gate", "panel_verdicts.json")))
        assert verdicts, "panel gate wrote no verdicts"
        for v in verdicts:
            assert v["n_positives"] == 2 and v["n_negatives"] == 1, v
            if v["keep"]:
                assert v["n_positives_bound"] == 2 and not v["negatives_bound"], v
        kept = json.load(open(os.path.join(
            info["run_dir"], "panel_gate", "metrics.json")))
        for row in kept:
            assert "human_specificity_pct" in row and "paralog_bsa" in row, row
        n_keep = sum(1 for v in verdicts if v["keep"])
        print(f"OK  panel pipeline: {len(verdicts)} designs -> {n_keep} passed the "
              f"counter-screen (2 positives + 1 negative, fan-out verified)")


def test_empty_gate_is_survivable():
    """A gate nobody passes must not crash the run — it must report and continue."""
    pipeline = os.path.join(ROOT, "pipelines", "binder_rfdiffusion.yaml")
    spec = yaml.safe_load(open(pipeline))
    for s in spec["steps"]:
        if s["id"] == "monomer_gate":
            s["filter"] = "plddt_monomer > 200"        # impossible
    with tempfile.TemporaryDirectory() as tmp:
        p2 = os.path.join(tmp, "impossible.yaml")
        yaml.safe_dump(spec, open(p2, "w"))
        info = run_pipeline(p2, MockExecutor(n_designs=24, seed=2), target=TARGET,
                            runs_dir=os.path.join(tmp, "runs"))
        kept = json.load(open(os.path.join(info["run_dir"],
                                           "monomer_gate", "metrics.json")))
        assert kept == [], "impossible gate should keep nothing"
    print("OK  impossible gate: run completed without crashing, kept 0")


if __name__ == "__main__":
    test_rfdiffusion_path_hotspots_given()
    test_boltzgen_path_hotspots_given()
    test_hotspot_discovery_runs_when_absent()
    test_panel_pipeline_counter_screens()
    test_empty_gate_is_survivable()
    print("\nAll mock pipeline tests passed.")
