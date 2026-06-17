---
name: proteinmpnn
description: Design amino-acid sequences for a binder backbone with ProteinMPNN while holding the target chain fixed. Use this whenever backbones need sequences before structure prediction — the second step of binder design, immediately after RFdiffusion and before ColabFold/AF2.
compatibility: requires the proteinmpnn .sif (key `proteinmpnn`). Supports vanilla ProteinMPNN and the dl_binder_design (ProteinMPNN-FastRelax) wrapper via `mode`.
---

# ProteinMPNN — sequence design (target fixed)

Designs sequences for the binder chain only; the target chain is frozen so the
designed sequence is optimised for the existing interface.

## Modes (`mode=`)
- `dl_binder_design` (default): the Bennett et al. ProteinMPNN-FastRelax wrapper used
  in the standard binder pipeline. Pairs naturally with the af2_initial_guess ColabFold mode.
- `vanilla`: stock `protein_mpnn_run.py`. More general; use if you are not running
  the dl_binder_design toolchain.

## Key parameters
- `seqs_per_bb=8` — sequences sampled per backbone.
- `temp=0.1` — sampling temperature; low keeps sequences conservative/foldable.
- The target chain is fixed and the binder chain designed. For vanilla this is done
  via a chains/fixed-positions jsonl; the wrapper handles it automatically.

## Input / Output
- Input: backbone PDBs from the upstream RFdiffusion step (`ctx.prev_dir`).
- Output: `seqs_*.fa` (or per-design FASTA) — N_backbones × seqs_per_bb sequences.

## Gotchas
- Confirm which chain is target vs binder before running; a swapped chain map silently
  designs the wrong side.
- `vanilla` mode needs a parse step over the backbone folder; the wrapper script does this.
