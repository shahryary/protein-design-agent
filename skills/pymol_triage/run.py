"""PyMOL interface triage on predicted complexes -> JobSpec.

Chains/region/hotspots are passed from the shared target spec (unified with pilot_filter)
as CLI flags to the bundled triage_interface_pymol.py.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext) -> JobSpec:
    tgt = ctx.target or {}
    region = tgt.get("region", "490-570")
    hotspots = ",".join(str(h) for h in (tgt.get("hotspots") or []))
    tchain = tgt.get("target_chain", "A")
    bchain = tgt.get("binder_chain", "B")
    out_tsv = f"{ctx.out_dir}/stage1_interface_report.tsv"
    command = [
        "bash", "-lc",
        (f"cd {ctx.out_dir} && pymol -cq {ctx.skill_dir}/triage_interface_pymol.py -- "
         f"{ctx.prev_dir} {out_tsv} --target-chain {tchain} --binder-chain {bchain} "
         f"--region {region} --hotspots {hotspots}"),
    ]
    return JobSpec(image="pymol", command=command,
                   outputs=["stage1_interface_report.tsv", "keep_stage1_all.txt"],
                   gpus=0, mem_gb=8, timeout_min=60, name="pymol_triage")
