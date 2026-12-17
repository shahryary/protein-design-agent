#!/usr/bin/env python3
"""Single-directory driver around the user's RFdiffusionAnalyzer.

Reuses the bundled analyze_pilot_results.py scoring verbatim, but runs on ONE pdb
dir, selects the top-N by quality_score, and writes framework-friendly outputs:
  metrics.json   — per-design records (incl. quality_score, hotspot_contacts, rg)
  keep_pilot.txt — the top-N pdb paths carried forward to sequence design

Usage:
  python pilot_run.py --indir <pdb_dir> --outdir <out> \
      --target-start <lo> --target-end <hi> --hotspots <r1,r2,...> --top-n 20
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_pilot_results import RFdiffusionAnalyzer, analyze_directory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--target-start", type=int, default=490)
    ap.add_argument("--target-end", type=int, default=570)
    # No default: these are target-specific residues and a leftover set from another
    # campaign scores contacts against the wrong positions without any error.
    ap.add_argument("--hotspots", default="")
    ap.add_argument("--binder-min", type=int, default=40)
    ap.add_argument("--binder-max", type=int, default=160)
    ap.add_argument("--top-n", type=int, default=20)
    a = ap.parse_args()

    hotspots = [int(x) for x in a.hotspots.split(",") if x.strip()]
    offsets = [h - a.target_start for h in hotspots]
    analyzer = RFdiffusionAnalyzer(a.target_start, a.target_end, offsets,
                                   binder_len=(a.binder_min, a.binder_max))
    results = analyze_directory(analyzer, a.indir, "pilot")  # already sorted by score desc

    os.makedirs(a.outdir, exist_ok=True)
    top = results[: a.top_n]
    # normalise to the framework schema (carry the design id from the filename)
    recs = [{"design": os.path.splitext(os.path.basename(r["file"]))[0],
             "quality_score": r["quality_score"],
             "hotspot_contacts": r["hotspot_contacts"],
             "radius_gyration": r["radius_gyration"],
             "num_residues": r["num_residues"]} for r in top]
    with open(os.path.join(a.outdir, "metrics.json"), "w") as fh:
        json.dump(recs, fh, indent=2)
    with open(os.path.join(a.outdir, "keep_pilot.txt"), "w") as fh:
        for r in top:
            fh.write(r["file"] + "\n")
    print(f"pilot_filter: kept top {len(top)} of {len(results)} backbones")


if __name__ == "__main__":
    main()
