#!/usr/bin/env python3
"""Test command construction with synthetic inputs and no external execution."""
import os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)                                   # for `core.jobspec`
from skills.colabfold import run as cf  # noqa: E402


def Ctx(out):
    """A real StepContext, so the test exercises the production dataclass."""
    from core.jobspec import StepContext
    return StepContext(
        run_dir=out, out_dir=out, prev_dir=out, target_pdb="/tmp/t.pdb",
        skill_dir=os.path.join(ROOT, "skills", "colabfold"),
        target={"target_pdb": "/tmp/t.pdb", "target_chain": "A", "region": "1-100",
                "panel": [{"id": "human", "role": "positive", "pdb": "/tmp/h.pdb",
                           "chain": "A", "region": "1-100"}]},
        containers={"colabfold": {"binary": "colabfold_batch", "sif": "/tmp/x.sif"}})


def fake_sinfo(states):
    """Patch subprocess.run so sinfo returns the given node states."""
    import subprocess
    real = subprocess.run

    def stub(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "sinfo":
            return types.SimpleNamespace(stdout="\n".join(states), returncode=0, stderr="")
        return real(cmd, *a, **k)
    subprocess.run = stub
    return real


def test_msa_node_fallback():
    import subprocess

    # --- 1. state detection
    real = fake_sinfo(["drain"])
    assert cf._nodelist_schedulable("msa-node") is False, "a DRAINED node must read unavailable"
    subprocess.run = real
    for st in ("drng", "down", "down*", "maint", "resv"):
        real = fake_sinfo([st]); ok = cf._nodelist_schedulable("n1"); subprocess.run = real
        assert ok is False, f"state {st!r} must read unavailable"
    for st in ("idle", "mix", "alloc", "idle*", "mix-"):
        real = fake_sinfo([st]); ok = cf._nodelist_schedulable("n1"); subprocess.run = real
        assert ok is True, f"state {st!r} must read available"
    real = fake_sinfo([]); ok = cf._nodelist_schedulable("ghost"); subprocess.run = real
    assert ok is False, "a node unknown to sinfo must read unavailable"
    assert cf._nodelist_schedulable(None) is True, "no nodelist = nothing to check"
    print("  ok  drained/down/unknown read unavailable; idle/mix/alloc read available")

    # --- 2. the build falls back when the node is drained
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        real = fake_sinfo(["drain"])
        spec = cf.build(Ctx(d), mode="target_msa", msa_nodelist="msa-node",
                        msa_db="primary_db", msa_mem_gb=256,
                        msa_db_fallback="alternate_db", msa_mem_gb_fallback=500)
        subprocess.run = real
        cmd = " ".join(spec.command)
        assert spec.nodelist in (None, ""), f"nodelist must be dropped, got {spec.nodelist!r}"
        assert "alternate_db" in cmd, "must search the shared DB"
        assert "primary_db" not in cmd, "must not still point at the node-local DB"
        assert spec.mem_gb == 500, f"memory must rise to the fallback, got {spec.mem_gb}"
        print("  ok  drained node -> nodelist dropped, shared DB, memory raised to 500G")

        # --- 3. the fast path is preserved when the node IS available
        real = fake_sinfo(["idle"])
        spec = cf.build(Ctx(d), mode="target_msa", msa_nodelist="msa-node",
                        msa_db="primary_db", msa_mem_gb=256)
        subprocess.run = real
        cmd = " ".join(spec.command)
        assert spec.nodelist == "msa-node", "available node must still be pinned"
        assert "primary_db" in cmd, "available node must use the fast node-local DB"
        assert spec.mem_gb == 256, "memory must not be inflated on the fast path"
        print("  ok  available node -> fast path unchanged (pinned, node-local DB)")

        # --- 4. opting out must still wait for the node
        real = fake_sinfo(["drain"])
        spec = cf.build(Ctx(d), mode="target_msa", msa_nodelist="msa-node",
                        msa_db="primary_db", msa_require_nodelist=True)
        subprocess.run = real
        assert spec.nodelist == "msa-node", "msa_require_nodelist=True must keep waiting"
        print("  ok  msa_require_nodelist=True still waits for the node")

    print("test_msa_node_fallback: PASS")


if __name__ == "__main__":
    test_msa_node_fallback()
