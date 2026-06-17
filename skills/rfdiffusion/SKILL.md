---
name: rfdiffusion
description: Generate de novo protein binder backbones against a target with RFdiffusion. Use this whenever the task involves designing a binder, scaffolding a motif, or generating protein backbones conditioned on a target structure and hotspot residues. Always the first step of a binder-design pipeline.
compatibility: requires the rfdiffusion .sif (key `rfdiffusion` in config/containers.yaml) and the Complex_beta checkpoint.
---

# RFdiffusion — binder backbone generation

Generates `N` binder backbones docked against a fixed target, biased toward a
chosen epitope via hotspot residues. Outputs backbone-only PDBs (target chain +
generated binder chain); sequence comes later from ProteinMPNN.

## Inputs
- `target_pdb` (via StepContext): the target structure. The target chain is kept fixed.
- `hotspots`: list of target residues to bias the interface toward, e.g. `["A30","A33","A34"]`.

## Key parameters (defaults are tuned for binders)
- `binder_len=(60,120)` — sampled binder length range.
- `n=100` — number of backbones. Designable yield is low, so oversample.
- `target_chain="A"`.
- Noise is set to **zero** (`noise_scale_ca=0`, `noise_scale_frame=0`). This is the
  standard binder trick — it sacrifices diversity for a much higher designable-fraction.
- Uses the **Complex_beta** checkpoint (PPI/binder model), not the base model.

## Output
- `bb_*.pdb` — one backbone per design.

## Gotchas
- Hotspots are the single biggest lever on success. Too many over-constrains; 2–4 is typical.
- The contig string must keep the full target chain fixed (`A1-999/0`) before the binder range.
- Backbones are not sequences — do not fold these directly; route to ProteinMPNN.
