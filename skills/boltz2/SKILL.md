---
name: boltz2
description: Orthogonal co-fold of the surviving complexes with Boltz-2. Boltz takes FASTA/YAML (not PDB), so this builds per-survivor target:binder FASTAs from the ColabFold complex_input.fasta, then runs `boltz predict` to produce mmCIF + PAE for an independent ipSAE check.
compatibility: needs boltz in the `boltz2` image; set containers.yaml `boltz2.binary` and `boltz2.cache` (model dir, bind it via `binds`). Affinity head is small-molecule only — use Boltz for structural confidence on protein binders, not affinity.
---

# boltz2 — orthogonal co-fold

`boltz_prep.py` reads the complex-gate survivors, normalises their ids (strips the
`_unrelaxed_rank…_seed_000` suffix), dedupes, and writes one Boltz FASTA per design
(chains A=target, B=binder) from complex_input.fasta. The job then sets writable cache dirs
(NUMBA/MPL/HOME/TRITON/XDG/TORCHINDUCTOR under the step dir, to stay off read-only /home) and
runs `boltz predict … --output_format mmcif --cache <model>`. Tunables: recycling_steps,
diffusion_samples, msa (default `empty` = single-sequence), extra.
