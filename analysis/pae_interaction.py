#!/usr/bin/env python3
"""Summarize predicted aligned error within and between chains."""
from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.design_id import design_id                      # noqa: E402


def chain_lengths(pdb, target_chain="A", binder_chain="B"):
    """(n_target, n_binder) counted as CA atoms in file order."""
    n = {}
    for l in open(pdb):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            n[l[21]] = n.get(l[21], 0) + 1
    return n.get(target_chain, 0), n.get(binder_chain, 0)


def pae_metrics(pae, nt, nb, target_first=True):
    """pae_interaction plus the two intra-chain means, for context."""
    a = np.asarray(pae, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        return None
    if a.shape[0] != nt + nb:
        return None
    ti = slice(0, nt) if target_first else slice(nb, nb + nt)
    bi = slice(nt, nt + nb) if target_first else slice(0, nb)
    cross = np.concatenate([a[bi, ti].ravel(), a[ti, bi].ravel()])
    return {
        "pae_interaction": float(cross.mean()),
        "pae_binder_to_target": float(a[bi, ti].mean()),
        "pae_target_to_binder": float(a[ti, bi].mean()),
        "pae_binder_intra": float(a[bi, bi].mean()),
        "pae_target_intra": float(a[ti, ti].mean()),
        # the best-case contact region: binders that touch at all have SOME low-PAE pairs
        # even when the mean is poor, so report the 10th percentile too.
        "pae_interaction_p10": float(np.percentile(cross, 10)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="ColabFold output dir")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paes = sorted(glob.glob(os.path.join(args.dir, "*predicted_aligned_error*.json")))
    if not paes:
        sys.exit(f"pae_interaction: no *predicted_aligned_error*.json in {args.dir}")

    rows, skipped = [], {}
    for pj in paes:
        d = design_id(re.sub(r"_predicted_aligned_error.*$", "",
                             os.path.basename(pj)))
        pdbs = glob.glob(os.path.join(args.dir, f"{d}_unrelaxed_rank_001*.pdb"))
        if not pdbs:
            skipped["no rank_001 pdb"] = skipped.get("no rank_001 pdb", 0) + 1
            continue
        nt, nb = chain_lengths(pdbs[0], args.target_chain, args.binder_chain)
        if not (nt and nb):
            skipped["single chain"] = skipped.get("single chain", 0) + 1
            continue
        try:
            raw = json.load(open(pj))
        except (OSError, ValueError):
            skipped["unreadable json"] = skipped.get("unreadable json", 0) + 1
            continue
        pae = raw.get("predicted_aligned_error") if isinstance(raw, dict) else raw
        m = pae_metrics(pae, nt, nb)
        if m is None:
            skipped[f"PAE shape != {nt}+{nb}"] = skipped.get(f"PAE shape != {nt}+{nb}", 0) + 1
            continue
        sc = glob.glob(os.path.join(args.dir, f"{d}_scores_rank_001*.json"))
        iptm = ptm = plddt = ""
        if sc:
            try:
                s = json.load(open(sc[0]))
                iptm, ptm = s.get("iptm", ""), s.get("ptm", "")
                if s.get("plddt"):
                    plddt = round(sum(s["plddt"]) / len(s["plddt"]), 2)
            except (OSError, ValueError):
                pass
        rows.append(dict(design=d, n_target=nt, n_binder=nb,
                         **{k: round(v, 3) for k, v in m.items()},
                         iptm=iptm, ptm=ptm, plddt=plddt))

    if not rows:
        sys.exit(f"pae_interaction: scored 0 of {len(paes)} ({skipped})")

    rows.sort(key=lambda r: r["pae_interaction"])
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    v = [r["pae_interaction"] for r in rows]
    med = sorted(v)[len(v) // 2]
    print(f"wrote {args.out} ({len(rows)} designs"
          + (f", skipped {skipped}" if skipped else "") + ")", file=sys.stderr)
    print(f"  pae_interaction: median {med:.2f}  best {min(v):.2f}  "
          f"<10 (Bennett threshold): {sum(1 for x in v if x < 10)}  "
          f"<15: {sum(1 for x in v if x < 15)}", file=sys.stderr)


if __name__ == "__main__":
    main()
