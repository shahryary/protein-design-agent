#!/usr/bin/env python3
"""Guard on the virtual-CB construction used to place pH-switch histidines.

This exists because of a real bug: the last term used `c` (the absolute C-atom coordinate)
instead of `cc` (the C-CA vector), which put the virtual CB a median of 27 A from its own CA
instead of 1.53 A. Nothing crashed — the reach and direction tests simply became meaningless,
and the step produced a confident list of switch positions computed from nonsense geometry.
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "skills", "his_switch"))
import pytest
import numpy as np                                        # noqa: E402
from his_switch_positions import virtual_cb, parse_pdb    # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_PDB = os.path.join(ROOT, "targets", "pdb", "6ARU_chainA.pdb")


def test_ideal_geometry() -> None:
    """On idealised backbone geometry the CB must sit ~1.53 A from CA."""
    n = np.array([0.0, 0.0, 0.0])
    ca = np.array([1.458, 0.0, 0.0])
    c = np.array([2.009, 1.420, 0.0])
    cb = virtual_cb(n, ca, c)
    d = float(np.linalg.norm(cb - ca))
    assert 1.3 < d < 1.75, f"|CB-CA| = {d:.2f} A, expected ~1.53"
    print(f"OK  ideal geometry: |CB-CA| = {d:.2f} A")


def test_against_real_cb() -> None:
    """Reconstruct CB for residues that have one, and compare."""
    if not os.path.exists(REAL_PDB):
        pytest.skip("Optional reference structure unavailable")
    at = parse_pdb(REAL_PDB)[0]["A"]
    errs = [float(np.linalg.norm(virtual_cb(a["N"], a["CA"], a["C"]) - a["CB"]))
            for a in at.values() if {"N", "CA", "C", "CB"} <= set(a)]
    assert errs, "no residues with a real CB to check against"
    med = float(np.median(errs))
    assert med < 0.35, (f"virtual CB is {med:.2f} A from the real CB (median over {len(errs)} "
                        f"residues) — the construction is wrong, so every reach/direction "
                        f"test built on it is meaningless")
    print(f"OK  vs real CB: median error {med:.3f} A over {len(errs)} residues")


if __name__ == "__main__":
    test_ideal_geometry()
    if os.path.exists(REAL_PDB):
        test_against_real_cb()
    print("\nvirtual_cb guards passed.")
