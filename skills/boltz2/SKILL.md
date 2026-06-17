---
name: boltz2
description: Re-fold surviving binder designs with Boltz-2 as an independent second-opinion structure predictor. Use this after the ColabFold gate to confirm designs with an orthogonal model — agreement between AF2 and Boltz-2 sharply reduces false positives. Do NOT use Boltz-2's affinity head to rank protein binders.
compatibility: requires the boltz2 .sif (key `boltz2`).
---

# Boltz-2 — orthogonal co-fold confirmation

Boltz-2 predicts the complex with a different model family than AF2. Running it only
on AF2 survivors and keeping designs both models agree on is the main false-positive
filter in this pipeline.

## Important: affinity head is for small molecules
Boltz-2's affinity output (binder probability + IC50) is trained for **protein–ligand**
pairs and does not handle multimeric/protein partners well. For a **protein binder**,
use only the *structural* confidence metrics here:
- `iptm` — interface confidence for the complex (higher is better).
- `pae_interaction` — interface PAE from Boltz-2.

If a target's binder is actually a small molecule, switch to the affinity head — that is
a different skill/configuration, not this one.

## Input / Output
- Input: gated survivor structures (`ctx.prev_dir`).
- Output: `*.cif` predictions and `metrics.json` (iptm, pae_interaction per design).

## Gotchas
- Heavier than af2_initial_guess; never run it on the full candidate set — survivors only.
- Boltz-2 does not output hydrogens; don't feed its raw output straight into MD/rescoring.
