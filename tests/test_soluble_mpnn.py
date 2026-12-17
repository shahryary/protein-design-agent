#!/usr/bin/env python3
"""Test command construction with synthetic inputs and no external execution."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)                                      # for `core.jobspec`
from skills.proteinmpnn import run as mpnn  # noqa: E402

FLAG = "--use_soluble_model"


def Ctx(tmp):
    """A real StepContext, so the test exercises the production dataclass."""
    from core.jobspec import StepContext
    return StepContext(
        run_dir=tmp, out_dir=os.path.join(tmp, "sequences"), prev_dir=tmp,
        target_pdb=os.path.join(tmp, "t.pdb"),
        skill_dir=os.path.join(ROOT, "skills", "proteinmpnn"),
        target={"binder_chain": "B"},
        containers={"proteinmpnn": {
            "sif": "/tmp/x.sif",
            "script_vanilla": "/opt/ProteinMPNN/protein_mpnn_run.py"}})


def backbones(tmp, n=3):
    """n survivor PDBs, found by the _survivors() fallback glob."""
    for i in range(n):
        open(os.path.join(tmp, "bb_%d.pdb" % i), "w").write("ATOM\nEND\n")
    return n


def script_calls(spec):
    """The per-backbone python invocations, excluding mkdir and friends."""
    shell = spec.command[-1]
    return [c.strip() for c in shell.split(" ; ")
            if "protein_mpnn_run.py" in c or "dl_interface_design.py" in c]


def test_soluble_sets_the_flag_on_every_call():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        n = backbones(tmp)
        spec = mpnn.build(Ctx(tmp), mode="soluble", temps=(0.1, 0.2))
        calls = script_calls(spec)
        assert len(calls) == n * 2, "expected one call per backbone per temperature"
        missing = [c for c in calls if FLAG not in c]
        assert not missing, ("%d of %d soluble calls lack %s -- the job would run vanilla "
                             "weights and exit 0" % (len(missing), len(calls), FLAG))
        print("  soluble: %s on all %d calls" % (FLAG, len(calls)))


def test_vanilla_never_sets_the_flag():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        backbones(tmp)
        spec = mpnn.build(Ctx(tmp), mode="vanilla", temps=(0.1,))
        calls = script_calls(spec)
        assert calls, "no calls emitted"
        leaked = [c for c in calls if FLAG in c]
        assert not leaked, "vanilla mode must not pass %s" % FLAG
        print("  vanilla: clean, %d calls" % len(calls))


def test_unknown_mode_refuses():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        backbones(tmp)
        for bad in ("soluable", "Soluble", "soluble_model", ""):
            try:
                mpnn.build(Ctx(tmp), mode=bad)
            except ValueError as e:
                assert "unknown mode" in str(e), "wrong error for %r: %s" % (bad, e)
            else:
                raise AssertionError(
                    "mode=%r was accepted. It falls through to vanilla, so the run would "
                    "design with the wrong weights while every log said otherwise." % bad)
        print("  unknown modes refused: soluable / Soluble / soluble_model / ''")


def test_ph_switch_works_under_soluble():
    """The conditional-binding challenges need the histidine constraint AND soluble weights."""
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        backbones(tmp)
        jf = os.path.join(tmp, "omit.jsonl")
        json.dump({"bb_0": {"B": [[], ""]}}, open(jf, "w"))
        spec = mpnn.build(Ctx(tmp), mode="soluble", omit_AA_jsonl=jf)
        calls = script_calls(spec)
        for c in calls:
            assert FLAG in c, "soluble flag lost when omit_AA_jsonl is set"
            assert "--omit_AA_jsonl" in c, "omit_AA_jsonl lost under soluble mode"
        print("  soluble + omit_AA_jsonl: both survive onto %d calls" % len(calls))


def test_dl_binder_design_still_rejects_omit_jsonl():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        backbones(tmp)
        try:
            mpnn.build(Ctx(tmp), mode="dl_binder_design", omit_AA_jsonl="/tmp/x.jsonl")
        except ValueError as e:
            assert "omit_AA_jsonl" in str(e)
            print("  dl_binder_design still refuses omit_AA_jsonl")
        else:
            raise AssertionError("dl_binder_design must reject omit_AA_jsonl")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS %s" % name)
            except Exception as e:                      # noqa: BLE001
                fails += 1
                print("FAIL %s: %s" % (name, e))
    print("\n%s" % ("all soluble-mode guards pass" if not fails
                    else "%d FAILED" % fails))
    sys.exit(1 if fails else 0)
