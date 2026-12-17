"""Backbone pilot filter (RFdiffusion designs) -> JobSpec.

Region and hotspots come from the shared target spec (single source of truth, unified
with pymol_triage). Runs the bundled RFdiffusionAnalyzer on the backbones, keeps top-N.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, top_n=20, target_range=None, hotspots=None) -> JobSpec:
    tgt = ctx.target or {}
    # The target-chain residue span in the RFdiffusion output == the CONTIG target range
    # (e.g. 1-100), NOT the epitope `region` (21-55). Chain identification (by length)
    # and the hotspot renumbering offset both depend on this span.
    span = target_range or tgt.get("target_range") or tgt.get("region")
    if not span:
        raise ValueError(
            "pilot_filter: no `target_range` or `region` on the target spec. Set one — "
            "there is no default, because a stale span from another campaign silently "
            "scores contacts against the wrong residues.")
    start, end = [int(x) for x in span.split("-")]
    hs = hotspots if hotspots is not None else tgt.get("hotspots", [])
    hotspots_str = ",".join(str(h) for h in (hs or []))
    binder_len = tgt.get("binder_len", [60, 120])
    command = [
        "python", f"{ctx.skill_dir}/pilot_run.py",
        "--indir", ctx.prev_dir or ctx.run_dir,
        "--outdir", ctx.out_dir,
        "--target-start", str(start),
        "--target-end", str(end),
        "--hotspots", hotspots_str,
        "--binder-min", str(binder_len[0]),
        "--binder-max", str(binder_len[1]),
        "--top-n", str(top_n),
    ]
    return JobSpec(image="pilot", command=command,
                   outputs=["metrics.json", "keep_pilot.txt"],
                   gpus=0, mem_gb=8, timeout_min=30, name="pilot_filter")
