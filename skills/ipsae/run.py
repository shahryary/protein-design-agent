"""Run DunbrackLab/IPSAE on each predicted complex -> metrics.json.

Scores ColabFold (pae.json + .pdb, cutoffs 15 15) or Boltz (pae.npz + .cif, 10 10).
A small in-container shim parses ipsae.py's chain-chain table (the `max` row) into the
normalised metrics schema; analysis.metrics also has a host-side parser (parse_ipsae_table)
as a fallback. TODO: confirm the pae/structure filename glob your predictor writes.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, source="colabfold") -> JobSpec:
    pae_cut, dist_cut = ("15", "15") if source == "colabfold" else ("10", "10")
    # iterate predictions in prev_dir, run ipsae.py per design, collect the `max` rows
    command = [
        "bash", "-lc",
        (f"python /app/IPSAE/score_dir.py --indir {ctx.prev_dir} --outdir {ctx.out_dir} "
         f"--pae-cutoff {pae_cut} --dist-cutoff {dist_cut} --source {source} "
         f"--emit {ctx.out_dir}/metrics.json"),
    ]
    return JobSpec(image="ipsae", command=command, outputs=["*.txt", "metrics.json"],
                   gpus=0, mem_gb=8, timeout_min=30, name=f"ipsae_{source}")
