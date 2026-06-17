"""Hotspot finder -> JobSpec (optional step 0).

Discovers (or echoes) the target hotspots and writes target_update.json, which the runner
merges into the shared spec so RFdiffusion/pilot/pymol all use the same epitope. Method
comes from the target spec (`hotspot_method`) or defaults to `given` when hotspots are
already provided, else `predict`.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, method=None, cutoff=5.0, top_k=6) -> JobSpec:
    tgt = ctx.target or {}
    method = method or tgt.get("hotspot_method") or ("given" if tgt.get("hotspots") else "predict")
    command = [
        "python", f"{ctx.skill_dir}/find_hotspots.py",
        "--method", method,
        "--target-pdb", ctx.target_pdb or "",
        "--target-chain", tgt.get("target_chain", "A"),
        "--given-hotspots", ",".join(str(h) for h in (tgt.get("hotspots") or [])),
        "--cutoff", str(cutoff), "--top-k", str(top_k),
        "--outdir", ctx.out_dir,
    ]
    if tgt.get("partner_chain"):
        command += ["--partner-chain", tgt["partner_chain"]]
    needs_gpu = 1 if method == "predict" else 0
    return JobSpec(image="hotspot_finder", command=command, outputs=["hotspots.json"],
                   gpus=needs_gpu, mem_gb=16, timeout_min=60, name=f"hotspot_finder_{method}")
