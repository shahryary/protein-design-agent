#!/usr/bin/env python3
"""Compare predicted and reference coordinates after target or binder alignment."""
from __future__ import annotations
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.design_id import design_id                      # noqa: E402


def ca_by_chain(path):
    """{chain: [(resnum, xyz)]} for CA atoms, in file order."""
    out = {}
    for l in open(path):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            try:
                out.setdefault(l[21], []).append(
                    (int(l[22:26]), np.array([float(l[30:38]), float(l[38:46]),
                                              float(l[46:54])])))
            except ValueError:
                continue
    return out


def kabsch(P, Q):
    """Rotation+translation taking P onto Q (both N x 3). Returns (R, t)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def rmsd(A, B):
    return float(np.sqrt(((A - B) ** 2).sum(axis=1).mean()))


def backbone_of(design: str) -> str:
    return re.sub(r"_T\d+p\d+_s\d+$", "", design_id(design))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", required=True, help="RFdiffusion output dir")
    ap.add_argument("--complexes", required=True, help="predicted complex PDB dir")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--out", default="rmsd_sc.csv")
    args = ap.parse_args()

    pdbs = sorted(glob.glob(os.path.join(args.complexes, "*.pdb")))
    if not pdbs:
        sys.exit(f"self_consistency_rmsd: no PDBs in {args.complexes}")

    rows, skipped = [], {}
    for p in pdbs:
        d = design_id(os.path.basename(p))
        bb_path = os.path.join(args.backbones, backbone_of(d) + ".pdb")
        if not os.path.exists(bb_path):
            skipped["no backbone"] = skipped.get("no backbone", 0) + 1
            continue
        pred, des = ca_by_chain(p), ca_by_chain(bb_path)
        pt, pb = pred.get(args.target_chain, []), pred.get(args.binder_chain, [])
        dt, db = des.get(args.target_chain, []), des.get(args.binder_chain, [])
        if not (pt and pb and dt and db):
            skipped["missing chain"] = skipped.get("missing chain", 0) + 1
            continue
        # Match by ORDER: the backbone keeps original PDB numbering, ColabFold renumbers to 1.
        nt, nb = min(len(pt), len(dt)), min(len(pb), len(db))
        if len(pt) != len(dt) or len(pb) != len(db):
            skipped["length mismatch"] = skipped.get("length mismatch", 0) + 1
        Pt = np.array([x for _, x in dt[:nt]])
        Qt = np.array([x for _, x in pt[:nt]])
        Pb = np.array([x for _, x in db[:nb]])
        Qb = np.array([x for _, x in pb[:nb]])

        R, t = kabsch(Pt, Qt)                      # superpose on the TARGET
        rmsd_sc = rmsd((R @ Pb.T).T + t, Qb)       # then measure the binder in that frame
        tgt_fit = rmsd((R @ Pt.T).T + t, Qt)       # how well the targets themselves agree

        Rb, tb = kabsch(Pb, Qb)                    # superpose on the BINDER
        rmsd_fold = rmsd((Rb @ Pb.T).T + tb, Qb)   # pure fold accuracy

        rows.append(dict(design=d, backbone=backbone_of(d), binder_len=nb,
                         rmsd_sc=round(rmsd_sc, 2), rmsd_fold=round(rmsd_fold, 2),
                         target_fit_rmsd=round(tgt_fit, 2)))

    if not rows:
        sys.exit(f"self_consistency_rmsd: scored 0 of {len(pdbs)} complexes ({skipped}). "
                 f"Check --backbones points at the RFdiffusion dir for THIS run.")
    rows.sort(key=lambda r: r["rmsd_sc"])
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sc = [r["rmsd_sc"] for r in rows]
    fo = [r["rmsd_fold"] for r in rows]
    tf = [r["target_fit_rmsd"] for r in rows]
    med = lambda v: sorted(v)[len(v) // 2]
    print(f"\nwrote {args.out} ({len(rows)} designs"
          + (f", skipped {skipped}" if skipped else "") + ")", file=sys.stderr)
    print(f"  rmsd_sc   (target-aligned, THE number): median {med(sc):.2f} A  "
          f"best {min(sc):.2f}  <2A: {sum(1 for x in sc if x < 2)}  "
          f"<5A: {sum(1 for x in sc if x < 5)}", file=sys.stderr)
    print(f"  rmsd_fold (binder-aligned, fold only) : median {med(fo):.2f} A  "
          f"<2A: {sum(1 for x in fo if x < 2)}", file=sys.stderr)
    # target_fit is NOT expected to be ~0: the backbone carries the crystal target while the
    # complex carries AF2's PREDICTION of it, and those genuinely differ — measured 2.57 A mean
    # CA deviation for one epitope region and 9.83 A for another on the same target. A
    # few angstroms is that real error. Only a gross value means the residue matching slipped,
    # since a mismatch pairs unrelated residues and lands in the tens of angstroms.
    print(f"  target_fit (AF2 target error, not 0)  : median {med(tf):.2f} A", file=sys.stderr)
    if med(tf) > 10.0:
        print(f"  WARNING target_fit median {med(tf):.1f} A is too large to be AF2 target "
              f"error — the residue matching has probably slipped (different target region "
              f"in --backbones vs --complexes), which makes rmsd_sc meaningless.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
