---
name: pilot_filter
description: Triage raw RFdiffusion backbones and keep the best per experiment BEFORE sequence design. Use right after RFdiffusion to cull on hotspot engagement, compactness (radius of gyration), and size — a non-folding, geometry-only filter. Selects the top-N designs by a composite quality score so ProteinMPNN only runs on promising backbones.
compatibility: needs biopython + numpy (the `pilot` container can be any light python image, or reuse rfdiffusion). Bundles analyze_pilot_results.py.
---

# pilot_filter — backbone triage (pre-sequence-design)

Scores each RFdiffusion design (target + binder in one PDB) on:
- **hotspot_contacts** — how many target hotspots the binder reaches (8 Å).
- **radius_gyration** — binder compactness.
- **num_residues** — size, with a bonus near the target length window.
- a composite **quality_score**, then keeps the top-N.

This is why it can run before ProteinMPNN: it judges geometry, not a folded structure,
so it needs no sequence.

## Parameters
- `target_start`, `target_end` — original target numbering of the epitope window (e.g. 490-570).
- `hotspots` — comma-separated original residue numbers. **Keep this consistent with the
  pymol_triage hotspot set** (define the epitope once).
- `top_n=20` — survivors carried forward per run.

## Output
- `metrics.json` — per-design scores.
- `keep_pilot.txt` — the top-N pdb paths for the sequence-design step.

## Notes / known issues in the bundled script
- `_check_clashes` samples 100 random atoms (unseeded) — unreliable and non-deterministic.
  It only nudges quality_score, so it adds ranking noise rather than filtering. Prefer an
  exhaustive Bio.PDB NeighborSearch clash count, or drop the clash term and let the
  pymol_triage / ipSAE stages judge clashes.
- Chain assignment uses residue count (target ≈ epitope-window length); add a guard if your
  binder length can match the target window.
