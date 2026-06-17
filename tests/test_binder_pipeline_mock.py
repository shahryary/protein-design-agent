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
          "hotspots": [496, 504, 507, 530, 533], "binder_len": [60, 120],
          "hotspot_method": "given"}


def _run(pipeline_file, steps):
    with tempfile.TemporaryDirectory() as tmp:
        info = run_pipeline(os.path.join(ROOT, "pipelines", pipeline_file),
                            MockExecutor(n_designs=24, seed=2),
                            target=TARGET, runs_dir=os.path.join(tmp, "runs"))
        for s in steps:
            assert s in info["steps"], f"missing step {s}"
            assert os.path.exists(os.path.join(info["run_dir"], s, "_manifest.json"))

        # complex_gate enforced the PyMOL interface thresholds
        cg = json.load(open(os.path.join(info["run_dir"], "complex_gate", "metrics.json")))
        assert all(r["specificity_pct"] >= 80 and r["bsa"] >= 600 and r["hbonds"] >= 3
                   and r["clashes"] <= 40 and r["iface_plddt"] >= 75 for r in cg)

        # final gate enforced ipSAE
        gated = json.load(open(os.path.join(info["run_dir"], "gate", "metrics.json")))
        assert all(r["ipsae"] > 0.7 and r["clashes"] == 0 for r in gated)

        # report ranked by descending ipSAE
        report = json.load(open(os.path.join(info["run_dir"], "report", "report.json")))
        ip = [r["ipsae"] for r in report if "ipsae" in r]
        assert ip == sorted(ip, reverse=True)
        return len(cg), len(gated)


def test_rfdiffusion_path():
    return _run("binder_rfdiffusion.yaml",
                ["hotspots", "backbones", "pilot_filter", "sequences", "fold_monomer", "monomer_gate",
                 "predict_complex", "pymol_triage", "complex_gate", "refold_boltz",
                 "score", "gate", "report"])


def test_boltzgen_path():
    return _run("binder_boltzgen.yaml",
                ["hotspots", "design", "predict_complex", "pymol_triage", "complex_gate",
                 "refold_boltz", "score", "gate", "report"])


if __name__ == "__main__":
    a = test_rfdiffusion_path()
    print(f"OK  Path A (RFdiffusion): complex_gate kept {a[0]}, ipSAE gate kept {a[1]}")
    b = test_boltzgen_path()
    print(f"OK  Path B (BoltzGen):    complex_gate kept {b[0]}, ipSAE gate kept {b[1]}")
