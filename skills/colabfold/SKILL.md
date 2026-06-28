---
name: colabfold
description: Fold sequences with ColabFold/AF2 in three modes — monomer (cull ProteinMPNN binders by pLDDT), complex (predict target:binder multimer with full PAE for ipSAE), af2_initial_guess. Each mode preps its own input FASTA, runs colabfold_batch, and parses outputs into metrics.json.
compatibility: needs colabfold_batch + params in the `colabfold` image. Set containers.yaml `colabfold.data` to the params/DB mount (-> --data) and bind it via `binds`. The bundled colabfold_io.py does prep/parse.
---

# colabfold — folding + culling

Driven by the bundled `colabfold_io.py` (prep -> colabfold_batch -> parse), so the runner
only ever sees a clean job. Key behaviours:

- **monomer**: gathers ProteinMPNN designs from `temp_*/seqs/*.fa` and **skips the first
  record in each file** (the poly-glycine RFdiffusion placeholder). Every kept sequence gets
  a provenance id `bb_<i>__T<temp>_s<sample>` so you always know which backbone, temperature
  and sample it came from. Folds single-sequence and writes `plddt_monomer` + the binder
  `sequence` into metrics.json (the sequence is threaded downstream).
- **complex**: takes the monomer-gate survivors (which still carry their `sequence`), builds
  `target:binder` multimer FASTAs, and folds them — writing the full PAE json that ipSAE
  needs. The target sequence comes from the spec (`target_seq`/`target_fasta`) or, by default,
  is read from a backbone's target chain under `/work` (robust even when the container's
  `/data` is the ColabFold DB rather than your PDBs).

`--data` is added automatically from containers.yaml `colabfold.data`. Use `msa_mode` /
`num_recycle` args (or `extra`) to tune.
