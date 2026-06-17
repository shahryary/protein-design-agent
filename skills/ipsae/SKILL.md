---
name: ipsae
description: Score predicted binder-target complexes with ipSAE (DunbrackLab/IPSAE) — the primary interface metric for selecting binder designs. Use immediately after any complex prediction (ColabFold or Boltz). Emits ipSAE plus pDockQ, pDockQ2 and LIS in one pass, and works on both AF2 PAE json and Boltz npz, so the same metric scores every predictor.
compatibility: requires the ipsae .sif (key `ipsae`) containing ipsae.py and numpy.
---

# ipSAE — interface scoring for selection

ipSAE is an interface-focused score derived from the PAE matrix; it discriminates real
interfaces better than raw ipTM. This is the project's main go/no-go metric (keep ipSAE > 0.7).

## Invocation
`python ipsae.py <pae_file> <structure> <pae_cutoff> <dist_cutoff>`
- ColabFold/AF2: `... pae.json model.pdb 15 15`
- Boltz: `... pae.npz model.cif 10 10`

So the same skill scores both the ColabFold complex step and the Boltz-2 consensus step —
consistent metric across predictors.

## Output (chain-chain table)
Columns include `ipSAE`, `ipSAE_d0chn`, `ipSAE_d0dom`, `ipTM_af`, `pDockQ`, `pDockQ2`, `LIS`.
For a 2-chain binder-target use the `Type == max` row. The wrapper parses this into
`metrics.json` records: `{design, ipsae, pdockq2, lis}`, and the analysis step adds the
interchain clash count and applies the gate.

## Requirement on the upstream step
ipSAE needs the **full PAE matrix**, so the prediction step must be ColabFold `complex`
mode (or Boltz with PAE export) — not af2_initial_guess.
