"""Run DunbrackLab/IPSAE on each predicted complex -> metrics.json.

Script path from containers.yaml (key `ipsae`): `script`. Scores ColabFold (15 15) or
Boltz (10 10); the analysis step parses the chain-chain `max` row.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, source="colabfold") -> JobSpec:
    cfg = (ctx.containers or {}).get("ipsae", {})
    script = cfg.get("script", "/app/IPSAE/score_dir.py")
    pae_cut, dist_cut = ("15", "15") if source == "colabfold" else ("10", "10")
    command = [
        "bash", "-lc",
        (f"python {script} --indir {ctx.prev_dir} --outdir {ctx.out_dir} "
         f"--pae-cutoff {pae_cut} --dist-cutoff {dist_cut} --source {source} "
         f"--emit {ctx.out_dir}/metrics.json"),
    ]
    return JobSpec(image="ipsae", command=command, outputs=["*.txt", "metrics.json"],
                   gpus=0, mem_gb=8, timeout_min=30, name=f"ipsae_{source}")
