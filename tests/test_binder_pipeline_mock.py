"""End-to-end smoke test of both binder paths on the mock executor (no GPU).

Run:  python tests/test_binder_pipeline_mock.py    (or: pytest tests/)
"""
import os, sys, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.executors import MockExecutor
from core.runner import run_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TARGET = {"name": "test", "target_pdb": "target.pdb", "target_chain": "A",
          "binder_chain": "B", "region": "490-570",
          "hotspots": [496, 504, 507, 530, 533], "binder_len": [60, 120]}


def _run(pipeline_file, steps, target=TARGET, find_hotspots=False):
    with tempfile.TemporaryDirectory() as tmp:
        info = run_pipeline(os.path.join(ROOT, "pipelines", pipeline_file),
                            MockExecutor(n_designs=24, seed=2), target=target,
                            runs_dir=os.path.join(tmp, "runs"), find_hotspots=find_hotspots)
        for s in steps:
            assert s in info["steps"], f"missing step {s}"
            assert os.path.exists(os.path.join(info["run_dir"], s, "_manifest.json"))
        cg = json.load(open(os.path.join(info["run_dir"], "complex_gate", "metrics.json")))
        assert all(r["specificity_pct"] >= 80 and r["bsa"] >= 600 and r["hbonds"] >= 3
                   and r["clashes"] <= 40 and r["iface_plddt"] >= 75 for r in cg)
        gated = json.load(open(os.path.join(info["run_dir"], "gate", "metrics.json")))
        assert all(r["ipsae"] > 0.7 and r["clashes"] == 0 for r in gated)
        report = json.load(open(os.path.join(info["run_dir"], "report", "report.json")))
        ip = [r["ipsae"] for r in report if "ipsae" in r]
        assert ip == sorted(ip, reverse=True)
        return info


# Tail present on every run, regardless of front-end:
TAIL = ["predict_complex", "pymol_triage", "complex_gate", "refold_boltz", "score", "gate", "report"]


def test_rfdiffusion_path_hotspots_given():
    # hotspots provided -> hotspot_finder is SKIPPED (no container needed)
    info = _run("binder_rfdiffusion.yaml",
                ["backbones", "pilot_filter", "sequences", "fold_monomer", "monomer_gate"] + TAIL)
    assert "hotspots" in info["skipped"], "hotspot_finder should be skipped when hotspots given"
    assert "hotspots" not in info["steps"]
    return info


def test_boltzgen_path_hotspots_given():
    info = _run("binder_boltzgen.yaml", ["design"] + TAIL)
    assert "hotspots" in info["skipped"]
    return info


def test_hotspot_discovery_runs_when_absent():
    # no hotspots in the spec -> hotspot_finder RUNS as step 0
    target = {k: v for k, v in TARGET.items() if k != "hotspots"}
    target["hotspot_method"] = "predict"
    info = _run("binder_rfdiffusion.yaml",
                ["hotspots", "backbones", "pilot_filter"], target=target)
    assert "hotspots" in info["steps"], "hotspot_finder should run when no hotspots are given"
    return info


if __name__ == "__main__":
    a = test_rfdiffusion_path_hotspots_given()
    print(f"OK  Path A (hotspots given): finder skipped={'hotspots' in a['skipped']}, "
          f"steps={len(a['steps'])}")
    b = test_boltzgen_path_hotspots_given()
    print(f"OK  Path B (hotspots given): finder skipped={'hotspots' in b['skipped']}")
    c = test_hotspot_discovery_runs_when_absent()
    print(f"OK  Discovery (no hotspots): finder ran={'hotspots' in c['steps']}")
