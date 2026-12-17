#!/usr/bin/env python3
"""Compare contacting residues across two aligned orthologs with matching region lengths."""
from __future__ import annotations
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.design_id import design_id                           # noqa: E402
from analysis.make_initial_guess import read_residues           # noqa: E402

AA3 = {"ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G",
       "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N",
       "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S", "THR": "T", "VAL": "V",
       "TRP": "W", "TYR": "Y"}


def seq_of(pdb, chain, region):
    lo, hi = (int(x) for x in region.split("-")[:2])
    res = read_residues(pdb, chain, lo, hi)
    return "".join(AA3.get(r[1], "X") for r in res), [r[0] for r in res]


def heavy_atoms(pdb, chain):
    """(coords Nx3, residue index per atom) for non-hydrogen atoms, residues in file order."""
    xyz, ridx = [], []
    cur, n = None, -1
    for l in open(pdb):
        if not l.startswith("ATOM") or l[21] != chain:
            continue
        name = l[12:16].strip()
        if name.startswith("H") or l[76:78].strip() == "H":
            continue
        key = (l[22:26], l[26])
        if key != cur:
            cur = key
            n += 1
        try:
            xyz.append((float(l[30:38]), float(l[38:46]), float(l[46:54])))
        except ValueError:
            continue
        ridx.append(n)
    return np.asarray(xyz, dtype=float), np.asarray(ridx, dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--complexes", required=True)
    ap.add_argument("--human-pdb", required=True)
    ap.add_argument("--human-region", required=True)
    ap.add_argument("--mouse-pdb", required=True)
    ap.add_argument("--mouse-region", required=True)
    ap.add_argument("--chain", default="A")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--cutoff", type=float, default=4.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    hseq, hres = seq_of(args.human_pdb, args.chain, args.human_region)
    mseq, mres = seq_of(args.mouse_pdb, args.chain, args.mouse_region)
    if len(hseq) != len(mseq):
        sys.exit(f"interface_conservation: human {len(hseq)} aa vs mouse {len(mseq)} aa. "
                 f"The two regions are not co-linear, so position i cannot be mapped "
                 f"index-wise; a real alignment is needed before this number means anything.")
    diff_idx = {i for i, (a, b) in enumerate(zip(hseq, mseq)) if a != b}
    ident = 1 - len(diff_idx) / len(hseq)
    print(f"  human/mouse: {len(hseq)} aa, identity {ident:.1%}, "
          f"{len(diff_idx)} differing positions", file=sys.stderr)
    if ident < 0.5:
        sys.exit("interface_conservation: under 50% index-wise identity — these regions are "
                 "almost certainly misaligned rather than genuinely divergent. Refusing.")

    pdbs = sorted(glob.glob(os.path.join(args.complexes, "*_unrelaxed_rank_001*.pdb")))
    if not pdbs:
        sys.exit(f"interface_conservation: no rank_001 PDBs in {args.complexes}")

    rows, skipped = [], {}
    for p in pdbs:
        d = design_id(os.path.basename(p))
        T, ti = heavy_atoms(p, args.target_chain)
        B, bi = heavy_atoms(p, args.binder_chain)
        if not len(T) or not len(B):
            skipped["missing chain"] = skipped.get("missing chain", 0) + 1
            continue
        nres = int(ti.max()) + 1
        if nres != len(hseq):
            skipped[f"target {nres} != {len(hseq)}"] = \
                skipped.get(f"target {nres} != {len(hseq)}", 0) + 1
            continue
        # contact = any heavy-atom pair within cutoff
        d2 = ((T[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        close = d2 <= args.cutoff ** 2
        hit = np.unique(ti[close.any(axis=1)])
        if not len(hit):
            skipped["no contacts"] = skipped.get("no contacts", 0) + 1
            continue
        nd = sum(1 for i in hit if i in diff_idx)
        rows.append(dict(
            design=d,
            n_iface_target_res=len(hit),
            n_nonconserved=nd,
            iface_identity_pct=round(100.0 * (1 - nd / len(hit)), 1),
            nonconserved_human=";".join(f"{hseq[i]}{hres[i]}" for i in hit if i in diff_idx),
            iface_human_resi=";".join(str(hres[i]) for i in hit),
        ))

    if not rows:
        sys.exit(f"interface_conservation: scored 0 of {len(pdbs)} ({skipped})")

    rows.sort(key=lambda r: (-r["iface_identity_pct"], r["n_nonconserved"]))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    perfect = sum(1 for r in rows if r["n_nonconserved"] == 0)
    v = sorted(r["iface_identity_pct"] for r in rows)
    print(f"wrote {args.out} ({len(rows)} designs"
          + (f", skipped {skipped}" if skipped else "") + ")", file=sys.stderr)
    print(f"  interface identity: median {v[len(v)//2]:.1f}%  "
          f"fully conserved interface (0 differing residues): {perfect}", file=sys.stderr)


if __name__ == "__main__":
    main()
