#!/usr/bin/env python3
"""Per-chain MSA in the Boltz-2 input.

Boltz takes the MSA per chain (">CHAIN|protein|<a3m or 'empty'>"). Until 2026-09-18
`boltz_prep.py` wrote the SAME value to both chains, so there was no way to give the
target its alignment without also fabricating one for the binder — or to drop the
binder's without discarding the target's. The two chains are not comparable: the
target is a natural protein with a real alignment; the binder is de novo and has none.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PREP = os.path.join(ROOT, "skills", "boltz2", "boltz_prep.py")


def _run(extra_args: list[str]) -> str:
    tmp = tempfile.mkdtemp()
    fa = os.path.join(tmp, "cx.fasta")
    with open(fa, "w") as fh:
        fh.write(">d1\nTARGETSEQ:BINDERSEQ\n")
    surv = os.path.join(tmp, "m.json")
    with open(surv, "w") as fh:
        json.dump([{"design": "d1"}], fh)
    out = os.path.join(tmp, "out")
    r = subprocess.run([sys.executable, PREP, "--survivors", surv,
                        "--complex-fasta", fa, "--outdir", out] + extra_args,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(os.path.join(out, "d1.fasta")) as fh:
        return fh.read()


def _msa_fields(fasta: str) -> dict:
    out = {}
    for line in fasta.splitlines():
        if line.startswith(">"):
            chain, _, msa = line[1:].split("|")
            out[chain] = msa
    return out


def test_default_is_unchanged():
    """No flags -> both chains single-sequence, exactly as before."""
    f = _msa_fields(_run([]))
    assert f == {"A": "empty", "B": "empty"}, f
    print("OK  default unchanged: both chains 'empty' (single-sequence)")


def test_target_msa_only():
    """The case that matters: target gets its alignment, binder gets none."""
    f = _msa_fields(_run(["--target-msa", "/msa/t.a3m", "--binder-msa", "empty"]))
    assert f["A"] == "/msa/t.a3m", f
    assert f["B"] == "empty", f
    assert f["A"] != f["B"], "target and binder must be independently settable"
    print("OK  target MSA applied to chain A only; binder stays single-sequence")


def test_target_msa_alone_does_not_leak_to_binder():
    """Setting only --target-msa must NOT hand the binder the same alignment."""
    f = _msa_fields(_run(["--target-msa", "/msa/t.a3m"]))
    assert f["A"] == "/msa/t.a3m" and f["B"] == "empty", f
    print("OK  --target-msa alone leaves the binder on 'empty'")


def test_legacy_msa_flag_still_applies_to_both():
    """The old --msa flag remains a fallback for both chains."""
    f = _msa_fields(_run(["--msa", "empty"]))
    assert f == {"A": "empty", "B": "empty"}, f
    print("OK  legacy --msa flag still works as the fallback")


if __name__ == "__main__":
    test_default_is_unchanged()
    test_target_msa_only()
    test_target_msa_alone_does_not_leak_to_binder()
    test_legacy_msa_flag_still_applies_to_both()
    print("\nAll per-chain MSA tests passed.")
