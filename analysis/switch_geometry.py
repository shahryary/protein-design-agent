#!/usr/bin/env python3
"""Report distances between specified residues in predicted complexes."""
from __future__ import annotations
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.design_id import design_id                      # noqa: E402

CARBOXYL_O = {"OE1", "OE2", "OD1", "OD2"}                 # GLU / ASP carboxylate oxygens
HIS_N = {"ND1", "NE2"}                                    # the titratable imidazole nitrogens
CONTACT_A = 8.0        # generous: a switch His should be well inside this of its carboxylate


def read_atoms(path):
    out = []
    for l in open(path):
        if l.startswith("ATOM"):
            try:
                out.append((l[21], int(l[22:26]), l[17:20].strip(), l[12:16].strip(),
                            (float(l[30:38]), float(l[38:46]), float(l[46:54]))))
            except ValueError:
                continue
    return out


def backbone_of(design: str) -> str:
    """`bb_s0_115_T0p1_s1` -> `bb_s0_115`, the key omit_AA.jsonl is written under."""
    return re.sub(r"_T\d+p\d+_s\d+$", "", design_id(design))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--complexes", required=True, help="dir of predicted complex PDBs")
    ap.add_argument("--omit-aa", required=True,
                    help="his_switch/omit_AA.jsonl — which His were DESIGNED as the switch")
    ap.add_argument("--carboxylates", required=True,
                    help="switch carboxylate residues in TARGET PDB numbering, e.g. 320,323")
    ap.add_argument("--region-start", type=int, required=True,
                    help="target region start (ColabFold renumbers chain A from 1)")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--contact", type=float, default=CONTACT_A)
    ap.add_argument("--out", default="switch_geometry.csv")
    args = ap.parse_args()

    pdb_carb = [int(x) for x in args.carboxylates.split(",") if x.strip()]
    off = args.region_start - 1
    want = {p - off for p in pdb_carb}                     # renumbered target residues
    print(f"switch carboxylates: PDB {pdb_carb} -> renumbered {sorted(want)} "
          f"(region starts {args.region_start})", file=sys.stderr)

    omit = json.load(open(args.omit_aa))
    designed = {}
    for bb, chains in omit.items():
        ent = chains.get(args.binder_chain) or []
        designed[bb] = set(ent[0][0]) if ent else set()

    pdbs = sorted(glob.glob(os.path.join(args.complexes, "*.pdb")))
    if not pdbs:
        sys.exit(f"switch_geometry: no PDBs in {args.complexes}")

    # Validate the renumbering offset on the first PDB before measuring anything. An
    # off-by-one in --region-start does NOT necessarily find zero carboxylates: it can land on
    # a different GLU/ASP and return a plausible, wrong distance. The switch carboxylates are
    # known to be GLU/ASP, so check the residue NAMES at the mapped positions.
    probe = read_atoms(pdbs[0])
    names = {a[1]: a[2] for a in probe if a[0] == args.target_chain}
    bad = {r: names.get(r, "MISSING") for r in sorted(want)
           if names.get(r) not in ("GLU", "ASP")}
    if bad:
        sys.exit(
            f"switch_geometry: --region-start {args.region_start} maps the switch carboxylates\n"
            f"  to residues that are NOT GLU/ASP: {bad}\n"
            f"  (PDB {pdb_carb} -> renumbered {sorted(want)} using offset {off}).\n"
            f"  The offset is wrong, or --carboxylates is in the wrong numbering. Refusing to\n"
            f"  measure distances to the wrong residues -- that yields a plausible, wrong\n"
            f"  answer rather than an error.")
    print(f"offset validated: renumbered {sorted(want)} are "
          f"{[names[r] for r in sorted(want)]}", file=sys.stderr)

    rows, no_carb = [], 0
    for p in pdbs:
        d = design_id(os.path.basename(p))
        bb = backbone_of(d)
        at = read_atoms(p)
        carb = [a for a in at
                if a[0] == args.target_chain and a[1] in want and a[3] in CARBOXYL_O]
        his = [a for a in at
               if a[0] == args.binder_chain and a[2] == "HIS" and a[3] in HIS_N]
        if not carb:
            no_carb += 1
            continue
        per = {}
        for h in his:
            m = min(math.dist(h[4], c[4]) for c in carb)
            per[h[1]] = min(per.get(h[1], 1e9), m)
        want_pos = designed.get(bb, set())
        des = {r: v for r, v in per.items() if r in want_pos}
        rows.append(dict(
            design=d, backbone=bb,
            n_his_total=len(per),
            n_his_designed=len(des),
            n_designed_in_contact=sum(1 for v in des.values() if v <= args.contact),
            n_any_in_contact=sum(1 for v in per.values() if v <= args.contact),
            min_dist_designed=round(min(des.values()), 2) if des else "",
            min_dist_any=round(min(per.values()), 2) if per else "",
            designed_dists="|".join(f"H{r}:{v:.1f}" for r, v in sorted(des.items())) or "-",
            switch_survived=int(bool(des) and min(des.values()) <= args.contact),
        ))

    if not rows:
        sys.exit(f"switch_geometry: scored 0 of {len(pdbs)} complexes. "
                 f"{no_carb} had no carboxylate oxygen at renumbered {sorted(want)} in chain "
                 f"{args.target_chain} — check --carboxylates and --region-start, which are "
                 f"almost certainly wrong. Refusing to report an empty result as 'no switch'.")

    rows.sort(key=lambda r: (-r["n_designed_in_contact"],
                             r["min_dist_designed"] if r["min_dist_designed"] != "" else 1e9))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    surv = sum(r["switch_survived"] for r in rows)
    print(f"\nwrote {args.out} ({len(rows)} designs"
          + (f", {no_carb} skipped for missing carboxylates" if no_carb else "") + ")",
          file=sys.stderr)
    print(f"switch survived prediction (>=1 designed His within {args.contact} A): "
          f"{surv}/{len(rows)} = {100 * surv / len(rows):.1f}%", file=sys.stderr)
    if not surv:
        print("  NOTE zero survivors. Expected when AF2 does not reproduce the designed pose "
              "(low ipTM) — do NOT read it as the switch design being wrong. Cross-check "
              "against ipTM before concluding anything.", file=sys.stderr)


if __name__ == "__main__":
    main()
