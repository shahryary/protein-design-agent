---
name: pymol_triage
description: Score predicted binder-target complexes on interface quality with PyMOL — epitope specificity, buried surface area, H-bonds, heavy-atom clashes, interface pLDDT, and hotspot engagement. Use after complex prediction as a gate that complements ipSAE: ipSAE judges interface confidence, this judges whether it is the RIGHT interface, on-epitope and well-packed.
compatibility: needs PyMOL (the `pymol` container). Bundles triage_interface_pymol.py.
---

# pymol_triage — interface quality (complex stage)

Runs on complexes with the target as chain A and binder as chain B. Per design it reports:
- **specificity_pct** — fraction of binder-interface contacts that land in the target
  epitope window (REGION) vs elsewhere. Catches off-target binders ipSAE would still score well.
- **bsa** — buried surface area (interface size).
- **hbonds**, **clashes** — interface H-bonds and heavy-atom close contacts (<2.2 Å).
- **iface_plddt** — mean pLDDT over interface CA atoms (from B-factors).
- **hotspots_hit** — how many hotspots the binder engages.

## How it fits
ipSAE = "confident interface"; pymol_triage = "correct, well-packed interface". Use both:
the `complex_gate` filters on these fields, and the final `gate` filters on ipSAE.

## Configuration (top of the bundled .py)
`TARGET_CHAIN`, `BINDER_CHAIN`, `REGION`, `HOTSPOTS`, and the keep thresholds. Keep
`HOTSPOTS`/`REGION` consistent with pilot_filter. Default keep thresholds: specificity ≥ 80,
BSA ≥ 600, H-bonds ≥ 3, clashes ≤ 40, interface pLDDT ≥ 75.

## Output
- `stage1_interface_report.tsv` — per-design metrics + a `keep` flag (read by complex_gate).
- `keep_stage1_all.txt` — the kept pdb paths.
