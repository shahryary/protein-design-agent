#!/usr/bin/env python3
"""Target panel: normalisation, validation, and the counter-screening gate.

The failures guarded here are all SILENT ones — a bad panel does not raise, it just
designs against the wrong structure or counter-screens against nothing, and the run
looks fine until the lab result comes back.
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.target import load_panel, TargetSpecError       # noqa: E402
from skills.analysis.metrics import panel_gate            # noqa: E402

LEGACY = {"name": "legacy", "target_pdb": "/t/x.pdb", "target_chain": "A",
          "region": "10-99", "hotspots": [44, 48], "target_range": "10-99",
          "binder_chain": "B", "binder_len": [60, 90]}

PANEL = {
    "name": "panel", "binder_chain": "B", "binder_len": [60, 90],
    "design_against": "human",
    "panel": {
        "human": {"role": "positive", "pdb": "/t/h.pdb", "chain": "A",
                  "region": "21-105", "hotspots": [44, 48]},
        "cyno": {"role": "positive", "pdb": "/t/c.pdb", "chain": "A"},
        "paralog": {"role": "negative", "pdb": "/t/p.pdb", "chain": "A"},
    },
}


def test_legacy_spec_normalises() -> None:
    p = load_panel(LEGACY)
    assert p.is_single and len(p.positives) == 1 and not p.negatives
    flat = p.as_design_spec()
    # generation-side skills must see EXACTLY what they saw before
    for k in ("target_pdb", "target_chain", "region", "hotspots", "target_range"):
        assert flat[k] == LEGACY[k], f"legacy key {k} changed: {flat[k]!r}"
    print("OK  legacy single-target spec normalises, flat keys preserved")


def test_panel_projects_design_member() -> None:
    p = load_panel(PANEL)
    flat = p.as_design_spec()
    # RFdiffusion must be conditioned on the DESIGN member, not an arbitrary one
    assert flat["target_pdb"] == "/t/h.pdb", flat["target_pdb"]
    assert flat["region"] == "21-105" and flat["hotspots"] == [44, 48]
    assert len(flat["panel"]) == 3
    assert [m["id"] for m in flat["panel"] if m["role"] == "negative"] == ["paralog"]
    print("OK  panel projects the design member onto the flat generation keys")


def test_design_against_a_negative_is_rejected() -> None:
    """The worst silent failure: generating against a structure we must AVOID."""
    bad = {**PANEL, "design_against": "paralog"}
    try:
        load_panel(bad)
    except TargetSpecError as exc:
        assert "NEGATIVE" in str(exc)
        print("OK  design_against a negative member is rejected")
        return
    raise AssertionError("designing against a negative member must not be allowed")


def test_other_invalid_panels() -> None:
    cases = {
        "unknown design_against": {**PANEL, "design_against": "nope"},
        "no positives": {"name": "x", "panel": {
            "a": {"role": "negative", "pdb": "/t/a.pdb"}}},
        "bad role": {"name": "x", "panel": {
            "a": {"role": "maybe", "pdb": "/t/a.pdb"}}},
        "member without pdb": {"name": "x", "panel": {"a": {"role": "positive"}}},
        "empty panel": {"name": "x", "panel": {}},
        "no target at all": {"name": "x"},
    }
    for label, spec in cases.items():
        try:
            load_panel(spec)
        except TargetSpecError:
            continue
        raise AssertionError(f"invalid panel accepted: {label}")
    print(f"OK  {len(cases)} invalid panel shapes all rejected")


def test_list_form_panel() -> None:
    spec = {"name": "l", "panel": [
        {"id": "a", "role": "positive", "pdb": "/t/a.pdb"},
        {"id": "b", "role": "negative", "pdb": "/t/b.pdb"}]}
    p = load_panel(spec)
    assert p.design_against == "a" and len(p.negatives) == 1
    print("OK  list-form panel accepted, design target defaults to first positive")


def test_per_chain_msa_on_panel_members():
    """Each member carries its OWN target MSA; the binder never gets one.

    The binder is de novo and has no evolutionary history, so an MSA for it is
    meaningless. The target is a natural protein and does have one. Writing a single
    MSA value to both chains — the behaviour before 2026-09-18 — either fabricated a
    binder alignment or discarded the target's.
    """
    spec = {"name": "msa", "design_against": "human", "panel": {
        "human": {"role": "positive", "pdb": "/t/h.pdb",
                  "target_msa": "/msa/human.a3m"},
        "cyno": {"role": "positive", "pdb": "/t/c.pdb",
                 "target_msa": "/msa/cyno.a3m"},
        "paralog": {"role": "negative", "pdb": "/t/p.pdb"}}}
    p = load_panel(spec)
    got = {m.id: m.target_msa for m in p.members}
    assert got == {"human": "/msa/human.a3m", "cyno": "/msa/cyno.a3m",
                   "paralog": None}, got
    # each ortholog keeps its OWN alignment, not a shared one
    assert got["human"] != got["cyno"]
    flat = p.as_design_spec()
    assert flat["target_msa"] == "/msa/human.a3m", "design member's MSA must project"
    print("OK  per-member target_msa: distinct per ortholog, projects from design member")


def _recs(design, human, cyno, paralog):
    """(specificity, bsa) triples -> per-member records."""
    out = []
    for member, role, (spec, bsa) in (("human", "positive", human),
                                      ("cyno", "positive", cyno),
                                      ("paralog", "negative", paralog)):
        out.append({"design": design, "member": member, "role": role,
                    "specificity_pct": spec, "bsa": bsa, "ipsae": 0.5})
    return out


BINDS = "specificity_pct >= 70 and bsa >= 500"


def test_panel_gate_verdicts() -> None:
    recs = (_recs("good", (88, 900), (82, 800), (10, 100))       # keep
            + _recs("half", (90, 950), (20, 200), (5, 90))       # missed a positive
            + _recs("promiscuous", (95, 990), (93, 980), (85, 900)))  # binds negative
    kept, verdicts = panel_gate(recs, BINDS)
    by = {v["design"]: v for v in verdicts}
    assert [k["design"] for k in kept] == ["good"]
    assert by["half"]["reason"] == "missed_positives"
    assert by["promiscuous"]["reason"] == "bound_negatives"
    assert by["promiscuous"]["negatives_bound"] == ["paralog"]
    print("OK  panel gate: keeps on-target, drops partial and promiscuous designs")


def test_require_positives_any() -> None:
    recs = _recs("half", (90, 950), (20, 200), (5, 90))
    kept, _ = panel_gate(recs, BINDS, require_positives="any")
    assert len(kept) == 1, "require_positives=any should keep a single-ortholog binder"
    kept_n, _ = panel_gate(recs, BINDS, require_positives=2)
    assert not kept_n, "require_positives=2 should reject it"
    print("OK  require_positives honours all / any / N")


def test_forbid_negatives_off() -> None:
    recs = _recs("promiscuous", (95, 990), (93, 980), (85, 900))
    kept, _ = panel_gate(recs, BINDS, forbid_negatives=False)
    assert len(kept) == 1, "with the counter-screen off, promiscuity is allowed"
    print("OK  forbid_negatives=False disables the counter-screen")


def test_merged_row_keeps_per_member_metrics() -> None:
    kept, _ = panel_gate(_recs("good", (88, 900), (82, 800), (10, 100)), BINDS)
    row = kept[0]
    assert row["human_specificity_pct"] == 88 and row["cyno_specificity_pct"] == 82
    assert row["paralog_bsa"] == 100
    assert row["specificity_pct"] == 88, "design-member metrics stay unprefixed for ranking"
    assert row["n_positives_bound"] == 2
    print("OK  survivor rows carry per-member metrics plus unprefixed design-member ones")


if __name__ == "__main__":
    test_legacy_spec_normalises()
    test_panel_projects_design_member()
    test_design_against_a_negative_is_rejected()
    test_other_invalid_panels()
    test_list_form_panel()
    test_per_chain_msa_on_panel_members()
    test_panel_gate_verdicts()
    test_require_positives_any()
    test_forbid_negatives_off()
    test_merged_row_keeps_per_member_metrics()
    print("\nAll target panel tests passed.")
