#!/usr/bin/env python3
"""Compute sequence isoelectric points and flag values relative to a supplied pH range."""
import argparse
import csv
import sys

from Bio.SeqUtils.ProtParam import ProteinAnalysis


def analyse(seq, ph_lo, ph_hi, basic_max):
    p = ProteinAnalysis(str(seq).strip().upper())
    pi = p.isoelectric_point()
    flags = []
    if ph_lo <= pi <= ph_hi:
        flags.append("PI_IN_ASSAY_WINDOW")
    elif ph_lo - 0.6 <= pi < ph_lo or ph_hi < pi <= ph_hi + 0.6:
        flags.append("PI_NEAR_ASSAY_WINDOW")
    if pi > basic_max:
        flags.append("PI_STRONGLY_BASIC")
    return {
        "pI": round(pi, 2),
        "charge_lo": round(p.charge_at_pH(ph_lo), 1),
        "charge_hi": round(p.charge_at_pH(ph_hi), 1),
        "pi_flags": "+".join(flags),
        "pi_hard_drop": int(bool({"PI_IN_ASSAY_WINDOW", "PI_STRONGLY_BASIC"} & set(flags))),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", required=True, help="csv with a sequence column")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ph-lo", type=float, required=True,
                    help="low end of the assay pH range (REQUIRED -- three stale pH defaults "
                         "have produced confident wrong answers in this project)")
    ap.add_argument("--ph-hi", type=float, required=True, help="high end of the assay pH range")
    ap.add_argument("--basic-max", type=float, default=9.0)
    ap.add_argument("--seq-col", default=None)
    ap.add_argument("--drop", action="store_true",
                    help="write only designs that pass; default is to ANNOTATE and keep all")
    a = ap.parse_args()
    if a.ph_lo > a.ph_hi:
        raise SystemExit("--ph-lo must not exceed --ph-hi")

    rows = list(csv.DictReader(open(a.designs)))
    if not rows:
        raise SystemExit("no rows")
    sc = a.seq_col or next((c for c in rows[0] if "seq" in c.lower()), None)
    if not sc:
        raise SystemExit(f"no sequence column found in {list(rows[0])}")

    import collections
    tally = collections.Counter()
    for r in rows:
        r.update(analyse(r[sc], a.ph_lo, a.ph_hi, a.basic_max))
        tally[r["pi_flags"] or "clean"] += 1

    n = len(rows)
    print(f"{n} designs, assay pH {a.ph_lo}-{a.ph_hi}, basic cutoff {a.basic_max}")
    for k, v in tally.most_common():
        note = ""
        if k == "PI_IN_ASSAY_WINDOW":
            note = "  <- crosses zero net charge DURING the assay"
        elif k == "PI_STRONGLY_BASIC":
            note = "  <- cell-free expression yield risk"
        print(f"  {k:<36}{v:>6} ({100*v/n:>4.1f}%){note}")
    keep = [r for r in rows if not r["pi_hard_drop"]]
    print(f"  {'PASS both tails':<36}{len(keep):>6} ({100*len(keep)/n:>4.1f}%)")

    out = keep if a.drop else rows
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {a.out} ({len(out)} rows, "
          f"{'filtered' if a.drop else 'annotated, nothing dropped'})")
    print("Apply at SELECTION, not before folding: this is a solubility/expression floor, not a")
    print("binding filter, and it must never be used to ORDER designs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
