"""In-process analysis for the binder pipeline: gating, consensus, ranking, reporting.

`load_metrics` prefers a normalised metrics.json; native AF2/Boltz output parsing is
left as a TODO hook (`_parse_native`) since exact field names depend on the .sif build.
"""
from __future__ import annotations
import glob
import json
import os

from core.design_id import design_id


def load_metrics(workdir: str) -> list[dict]:
    """Records from a step's output directory.

    When a step fanned out over a target panel it writes one subdirectory per member
    (`<step>/<member_id>/metrics.json` or `.../stage1_interface_report.tsv`); those are
    concatenated so the panel gate sees every (design, member) pairing. A flat
    single-target layout still works unchanged.
    """
    flat = _load_one(workdir)
    if flat:
        return flat

    recs: list[dict] = []
    for sub in sorted(glob.glob(os.path.join(workdir, "*", ""))):
        member = os.path.basename(os.path.normpath(sub))
        for r in _load_one(sub):
            r.setdefault("member", member)
            r.setdefault("role", "positive")
            recs.append(r)
    return recs


def _load_one(workdir: str) -> list[dict]:
    mj = os.path.join(workdir, "metrics.json")
    if os.path.exists(mj):
        with open(mj) as fh:
            return json.load(fh)
    tsv = os.path.join(workdir, "stage1_interface_report.tsv")
    if os.path.exists(tsv):
        return parse_pymol_tsv(tsv)
    return _parse_native(workdir)


def parse_pymol_tsv(path: str) -> list[dict]:
    """Parse triage_interface_pymol.py output into per-design records."""
    rows = []
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            vals = line.rstrip("\n").split("\t")
            r = dict(zip(header, vals))
            # ONE canonical id across every step, or the panel gate cannot group a
            # design's pairings. See core/design_id.py.
            r["design"] = design_id(r.get("pdb", ""))
            for k in ("specificity_pct", "bsa", "iface_plddt"):
                if r.get(k) not in (None, ""):
                    r[k] = float(r[k])
            for k in ("hbonds", "clashes", "binder_len", "hotspots_hit", "keep"):
                if r.get(k) not in (None, ""):
                    r[k] = int(float(r[k]))
            rows.append(r)
    return rows


def _parse_native(workdir: str) -> list[dict]:
    # TODO: parse af2_initial_guess score file / colabfold *_scores.json /
    #   boltz confidence json into the normalised schema below. Until then,
    #   skills are configured to emit metrics.json directly.
    return []


def parse_ipsae_table(path: str) -> dict:
    """Parse one ipsae.py chain-chain table; return the `max`-row scores.

    Columns (see DunbrackLab/IPSAE README): Chn1 Chn2 PAE Dist Type ipSAE
    ipSAE_d0chn ipSAE_d0dom ipTM_af ... pDockQ pDockQ2 LIS ...
    """
    rows = []
    with open(path) as fh:
        header = None
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "Chn1":
                header = parts
                continue
            if header and len(parts) >= len(header):
                rows.append(dict(zip(header, parts)))
    pick = next((r for r in rows if r.get("Type") == "max"), rows[0] if rows else {})
    g = lambda k: float(pick[k]) if k in pick else None
    return {"ipsae": g("ipSAE"), "iptm": g("ipTM_af"),
            "pdockq2": g("pDockQ2"), "lis": g("LIS")}


def count_interface_clashes(pdb_path: str, chain_a="A", chain_b="B",
                            cutoff=2.2) -> int:
    """Count heavy-atom interchain clashes (no deps; parses ATOM lines)."""
    a, b = [], []
    with open(pdb_path) as fh:
        for ln in fh:
            if not ln.startswith(("ATOM", "HETATM")):
                continue
            if ln[76:78].strip() == "H" or ln[12:16].strip().startswith("H"):
                continue
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            (a if ln[21] == chain_a else b).append(xyz)
    c2 = cutoff * cutoff
    return sum(1 for p in a for q in b
               if (p[0]-q[0])**2 + (p[1]-q[1])**2 + (p[2]-q[2])**2 < c2)


def write_metrics(out_dir: str, records: list[dict]) -> None:
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(records, fh, indent=2)


def apply_filter(records: list[dict], expr: str) -> list[dict]:
    # expr is trusted pipeline config (see SKILL.md security note).
    out = []
    for r in records:
        try:
            if eval(expr, {"__builtins__": {}}, dict(r)):
                out.append(r)
        except Exception:
            pass
    return out


def merge_consensus(*record_lists: list[dict]) -> list[dict]:
    """Left-join later predictors onto the first list (the gated survivors).

    The first list defines which designs appear; subsequent lists (e.g. Boltz-2)
    only attach fields to matching designs, prefixed `boltz_`.
    """
    if not record_lists:
        return []
    by_id = {r["design"]: {"design": r["design"],
                           **{k: v for k, v in r.items() if k != "design"}}
             for r in record_lists[0]}
    for recs in record_lists[1:]:
        for r in recs:
            if r["design"] in by_id:
                for k, v in r.items():
                    if k != "design":
                        by_id[r["design"]][f"boltz_{k}"] = v
    return list(by_id.values())


_HIGHER_BETTER = ("ipsae", "iptm", "plddt", "pdockq", "lis")


def rank(records: list[dict], keys: list[str]) -> list[dict]:
    def direction(k):  # negate higher-is-better so plain ascending sort works
        return -1 if any(t in k for t in _HIGHER_BETTER) else 1

    def key(r):
        return tuple(direction(k) * r[k] for k in keys if k in r)
    return sorted(records, key=key)


def write_report(out_dir: str, ranked: list[dict]) -> None:
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(ranked, fh, indent=2)
    cols = ["design", "ipsae", "plddt_complex", "clashes", "pdockq2", "boltz_ipsae"]
    lines = ["# Binder design report", "",
             f"{len(ranked)} designs passed the ipSAE gate.", "",
             "Ranked by ipSAE (higher is better).", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in ranked:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Panel gating: "binds every positive AND no negative"
# ---------------------------------------------------------------------------

def panel_gate(records: list[dict], binds_expr: str, *,
               require_positives="all", forbid_negatives: bool = True,
               design_key: str = "design") -> tuple[list[dict], list[dict]]:
    """Aggregate per-(design, member) records into one verdict per design.

    Each input record is one design evaluated against one panel member and must carry
    `member` and `role` (written by the evaluation skills when they fan out over the
    panel). `binds_expr` decides what counts as BOUND for a single pairing — the same
    kind of expression the ordinary gates use.

    Each verdict reflects the configured metric rules, not experimental evidence.

    `require_positives` is "all", "any", or an int N.

    Returns (survivors, verdicts) where verdicts explains every design, kept or not —
    a dropped design is evidence about the target, so it is never silently discarded.
    """
    by_design: dict[str, list[dict]] = {}
    for r in records:
        by_design.setdefault(r.get(design_key), []).append(r)

    survivors, verdicts = [], []
    for design, recs in by_design.items():
        pos = [r for r in recs if r.get("role", "positive") == "positive"]
        neg = [r for r in recs if r.get("role") == "negative"]
        bound_pos = [r for r in pos if _binds(r, binds_expr)]
        bound_neg = [r for r in neg if _binds(r, binds_expr)]

        need = (len(pos) if require_positives == "all"
                else 1 if require_positives == "any"
                else int(require_positives))
        ok_pos = len(bound_pos) >= need
        ok_neg = (not bound_neg) if forbid_negatives else True

        verdict = {
            design_key: design,
            "n_positives": len(pos), "n_positives_bound": len(bound_pos),
            "n_negatives": len(neg), "n_negatives_bound": len(bound_neg),
            "positives_bound": sorted(r.get("member", "?") for r in bound_pos),
            "negatives_bound": sorted(r.get("member", "?") for r in bound_neg),
            "keep": bool(ok_pos and ok_neg),
            "reason": ("ok" if ok_pos and ok_neg
                       else "missed_positives" if not ok_pos
                       else "bound_negatives"),
        }
        verdicts.append(verdict)
        if verdict["keep"]:
            survivors.append({**_merge_design_records(recs, design_key, design), **{
                k: verdict[k] for k in
                ("n_positives", "n_positives_bound", "n_negatives_bound")}})
    return survivors, verdicts


def _binds(record: dict, expr: str) -> bool:
    try:
        return bool(eval(expr, {"__builtins__": {}}, dict(record)))
    except Exception:
        return False


def _merge_design_records(recs: list[dict], design_key: str, design) -> dict:
    """One row per design: the design-side fields, plus per-member metrics prefixed.

    The design member's own metrics stay unprefixed so downstream ranking
    (`rank_by: [ipsae]`) keeps working on the structure we designed against.
    """
    merged = {design_key: design}
    for r in recs:
        member = r.get("member", "?")
        for k, v in r.items():
            if k in (design_key, "member", "role"):
                continue
            merged[f"{member}_{k}"] = v
    primary = next((r for r in recs if r.get("role", "positive") == "positive"), recs[0])
    for k, v in primary.items():
        if k not in (design_key, "member", "role"):
            merged.setdefault(k, v)
    return merged


def write_verdicts(out_dir: str, verdicts: list[dict]) -> None:
    """Explain every design the panel gate saw, kept or dropped."""
    with open(os.path.join(out_dir, "panel_verdicts.json"), "w") as fh:
        json.dump(verdicts, fh, indent=2)
