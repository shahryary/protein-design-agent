"""Boltz-2 orthogonal co-fold confirmation -> JobSpec.

Binary from containers.yaml (key `boltz2`): `binary` (default `boltz`). Structural
confidence only (iptm, interface PAE) for protein binders — affinity head is small-molecule.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, recycles=3) -> JobSpec:
    cfg = (ctx.containers or {}).get("boltz2", {})
    binary = cfg.get("binary", "boltz")
    command = [binary, "predict", ctx.prev_dir, "--out_dir", ctx.out_dir,
               "--recycling_steps", str(recycles), "--write_confidence"]
    return JobSpec(image="boltz2", command=command, outputs=["*.cif", "metrics.json"],
                   gpus=1, mem_gb=32, timeout_min=180, name="boltz2")
