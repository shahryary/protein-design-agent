#!/usr/bin/env python3
"""One canonical design id across every step.

Cross-step joins — the consensus merge, and above all the panel gate grouping a design's
pairings against each panel member — depend on every step producing the same key. Two
bugs lived here:

  1. Two independent regexes (metrics.parse_pymol_tsv, boltz_prep._clean) disagreed on
     the `_rank_NNN` and `_scores_rank_NNN` forms.
  2. `os.path.splitext` truncated ids at the ProteinMPNN sampling temperature
     ("…-T_0.12-…" -> "…-T_0"), which is the naming scheme these tools produce.

Neither raises. A design whose ids fail to collapse just looks like it was never
evaluated against some members, and the counter-screen silently drops it.
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.design_id import design_id                     # noqa: E402

# The naming convention RFdiffusion -> ProteinMPNN -> ColabFold actually produces.
# The dot in the sampling temperature ("T_0.12") is the part that matters: splitext
# would truncate the id there.
REAL = "design_042-T_0.12-sample_5_ref26"


def test_all_step_forms_collapse():
    forms = [
        REAL,
        f"{REAL}.pdb",
        f"{REAL}_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_000.pdb",
        f"{REAL}_relaxed_rank_001_alphafold2_multimer_v3_model_1.pdb",
        f"{REAL}_scores_rank_001_alphafold2_multimer_v3_model_1.json",
        f"{REAL}_predicted_aligned_error_v1.json",
        f"{REAL}_rank_001_model_1",
        f"{REAL}_boltz2",
        f"/abs/path/to/{REAL}_unrelaxed_rank_001_model_3.pdb",
    ]
    ids = {design_id(f) for f in forms}
    assert ids == {REAL}, f"forms did not collapse to one id: {ids}"
    print(f"OK  {len(forms)} step-specific forms collapse to '{REAL}'")


def test_temperature_dot_survives():
    """splitext would cut '…-T_0.12-sample_5' down to '…-T_0'."""
    assert design_id(REAL) == REAL
    assert design_id(f"{REAL}.pdb") == REAL
    assert "T_0.12" in design_id(f"{REAL}_unrelaxed_rank_001_x.pdb")
    assert design_id("bb_s0_0_T0.1_s3") == "bb_s0_0_T0.1_s3"
    print("OK  sampling temperature ('T_0.12', 'T0.1') survives normalisation")


def test_boltz_prep_agrees():
    """boltz_prep carries an inline copy for in-container use — it must agree."""
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills", "boltz2"))
    import boltz_prep
    for f in (REAL, f"{REAL}.pdb", f"{REAL}_scores_rank_001_x.json",
              f"{REAL}_rank_002_model_1", f"{REAL}_boltz2", "bb_s0_0_T0.1_s3"):
        assert boltz_prep._clean(f) == design_id(f), (
            f"boltz_prep disagrees on {f!r}: "
            f"{boltz_prep._clean(f)!r} vs {design_id(f)!r}")
    print("OK  boltz_prep's in-container copy agrees with core.design_id")


def test_edge_cases():
    assert design_id("") == ""
    assert design_id(None) == ""
    assert design_id("plain_name") == "plain_name"
    # a bare dot that is not a known extension must be preserved
    assert design_id("weird.name.v2") == "weird.name.v2"
    print("OK  empty/None/plain/dotted-but-not-an-extension names handled")


if __name__ == "__main__":
    test_all_step_forms_collapse()
    test_temperature_dot_survives()
    test_boltz_prep_agrees()
    test_edge_cases()
    print("\nAll design-id tests passed.")
