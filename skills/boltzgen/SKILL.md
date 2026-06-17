---
name: boltzgen
description: Generate binder designs end-to-end with BoltzGen — the alternate design path to RFdiffusion+ProteinMPNN. Use when the user selects the BoltzGen pipeline. BoltzGen unifies generation, inverse folding (BoltzIF) and Boltz-2 validation in one model, so this path needs NO separate RFdiffusion or ProteinMPNN; its designs already carry sequences and fold.
compatibility: requires the boltzgen .sif (key `boltzgen`).
---

# BoltzGen — end-to-end binder generation (Path B)

All-atom generative model that designs binders (proteins, peptides, nanobodies) against a
target, with inverse folding and validation built in. Because it outputs sequenced,
folded designs, this path skips ProteinMPNN and the monomer cull and feeds straight into
the shared validation tail (ColabFold complex -> ipSAE -> gate -> report), so designs from
both paths are ranked by the same ipSAE metric.

## Inputs
- `target_pdb` (via StepContext) and `hotspots` / binding-site residues.
- `protocol`: BoltzGen ships defaults (e.g. protein-anything, nanobody). Default `protein`.

## Key parameters
- `n=100` — designs to generate.
- `binder_len=(60,120)`.
- `protocol="protein"`.

## Output
- Designed complexes with sequences (`*.cif` / `*.pdb`) — ready for the shared tail.

## Notes
- For protein targets, rank on ipSAE in the shared tail (not Boltz-2 affinity, which is
  for small-molecule targets). For a small-molecule target, BoltzGen's Boltz-2 affinity
  output is meaningful and can be used directly.
