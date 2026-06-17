"""Boltz-2 orthogonal co-fold confirmation -> JobSpec.

Structural confidence only (iptm, interface PAE) for protein binders. The affinity
head is intentionally not invoked here — see SKILL.md. TODO: confirm in-container
entrypoint and how confidence is written for your .sif.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, recycles=3) -> JobSpec:
    command = [
        "boltz", "predict", ctx.prev_dir,
        "--out_dir", ctx.out_dir,
        "--recycling_steps", str(recycles),
        "--write_confidence",          # iptm / pae -> metrics.json (parser normalises)
    ]
    return JobSpec(image="boltz2", command=command, outputs=["*.cif", "metrics.json"],
                   gpus=1, mem_gb=32, timeout_min=180, name="boltz2")
