"""Backbone pilot filter (RFdiffusion designs) -> JobSpec.

Region and hotspots come from the shared target spec (single source of truth, unified
with pymol_triage). Runs the bundled RFdiffusionAnalyzer on the backbones, keeps top-N.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, top_n=20, region=None, hotspots=None) -> JobSpec:
    tgt = ctx.target or {}
    region = region or tgt.get("region", "490-570")
    start, end = [int(x) for x in region.split("-")]
    hs = hotspots if hotspots is not None else tgt.get("hotspots", [])
    hotspots_str = ",".join(str(h) for h in (hs or []))
    command = [
        "python", f"{ctx.skill_dir}/pilot_run.py",
        "--indir", ctx.prev_dir or ctx.run_dir,
        "--outdir", ctx.out_dir,
        "--target-start", str(start),
        "--target-end", str(end),
        "--hotspots", hotspots_str,
        "--top-n", str(top_n),
    ]
    return JobSpec(image="pilot", command=command,
                   outputs=["metrics.json", "keep_pilot.txt"],
                   gpus=0, mem_gb=8, timeout_min=30, name="pilot_filter")
