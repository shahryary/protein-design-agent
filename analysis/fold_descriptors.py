#!/usr/bin/env python3
"""Summarize secondary structure and topology for a selected chain."""
from __future__ import annotations
import argparse, glob, math, os, csv


def ca_coords(pdb, chain="B"):
    out = []
    for line in open(pdb):
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain:
            out.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return out


def _d(a, b):
    return math.dist(a, b)


def descriptors(ca):
    n = len(ca)
    if n < 10:
        return None
    # Both constraints are required. The i->i+4 test ALONE (5.0-6.8 A) is far too permissive:
    # it fires on turns, 3-10 helices and some loops, and measured 2026-10-01 it returned
    # frac_helical 0.97-1.00 for every design in the pool -- including calling a COMPACT
    # 79-residue binder (rg_norm 2.23) one continuous 79-residue helix, which is geometrically
    # impossible. Adding the tighter i->i+3 window fixes it. rg_norm and contact_order were
    # unaffected (pure geometry), which is why the novelty separation below still stands.
    hel = [False] * n
    for i in range(n - 4):
        if 4.8 <= _d(ca[i], ca[i + 3]) <= 5.6 and 5.8 <= _d(ca[i], ca[i + 4]) <= 6.6:
            for j in range(i, i + 5):
                hel[j] = True
    frac = sum(hel) / n
    segs, run = [], 0
    for h in hel:
        if h:
            run += 1
        else:
            if run >= 6:
                segs.append(run)
            run = 0
    if run >= 6:
        segs.append(run)
    cen = [sum(c[k] for c in ca) / n for k in range(3)]
    rg = math.sqrt(sum(_d(c, cen) ** 2 for c in ca) / n)
    pairs, tot = 0, 0
    for i in range(n):
        for j in range(i + 3, n):
            if _d(ca[i], ca[j]) < 8.0:
                pairs += 1
                tot += j - i
    return {
        "n_res": n,
        "frac_helical": round(frac, 3),
        "n_helices": len(segs),
        "mean_helix": round(sum(segs) / len(segs), 1) if segs else 0.0,
        "rg_norm": round(rg / (n ** 0.38), 3),
        "contact_order": round(tot / pairs / n, 4) if pairs else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdbs", required=True, help="glob of complex or monomer PDBs")
    ap.add_argument("--chain", default="B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(a.pdbs)):
        ca = ca_coords(p, a.chain)
        d = descriptors(ca)
        if not d:
            continue
        d["design"] = os.path.basename(p).split("_unrelaxed")[0]
        rows.append(d)
    if not rows:
        raise SystemExit(f"fold_descriptors: no chain {a.chain} CA atoms in {a.pdbs} — "
                         f"wrong chain id? (complexes here are target=A, binder=B)")
    cols = ["design", "n_res", "frac_helical", "n_helices", "mean_helix",
            "rg_norm", "contact_order"]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} designs)")


if __name__ == "__main__":
    main()
