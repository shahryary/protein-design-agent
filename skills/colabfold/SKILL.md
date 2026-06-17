---
name: colabfold
description: Predict structures with AlphaFold2 via ColabFold. Use in `monomer` mode for the cheap binder foldability cull after ProteinMPNN, and in `complex` mode to predict the binder-target complex and emit the full PAE matrix that the ipSAE step needs. The hard validation/filter stage of binder design.
compatibility: requires the colabfold .sif (key `colabfold`). af2_initial_guess mode also needs the dl_binder_design scripts inside the image.
---

# ColabFold (AF2) — folding & complex prediction

## Modes (`mode=`)
- `monomer`: fold the binder **alone**, single-sequence (no MSA). Cheap pre-cull — keep
  designs whose monomer folds confidently (pLDDT > 80, ideally also low RMSD to the
  RFdiffusion backbone). Run this before the expensive complex step.
- `complex` (default): full multimer prediction. **Writes the PAE json** consumed by the
  ipSAE step. Use this — not af2_initial_guess — whenever ipSAE scoring follows.
- `af2_initial_guess`: dl_binder_design fast complex path. Produces summary scores only
  (no full PAE matrix), so it cannot feed ipSAE. Use only if you score on iPAE directly.

## Why ProteinMPNN must come first
AF2 needs a sequence; an RFdiffusion backbone has none. Order is always
RFdiffusion -> ProteinMPNN -> (monomer cull) -> complex.

## Faster alternative for the cull
ESMFold is single-sequence and much faster than ColabFold; for de novo binders (no
meaningful MSA) it is ideal for the monomer cull. Add an `esmfold` .sif + skill to swap it in.

## Output
- monomer: binder PDBs + per-design pLDDT.
- complex: complex PDBs + `*predicted_aligned_error*.json` (the PAE matrix for ipSAE).
