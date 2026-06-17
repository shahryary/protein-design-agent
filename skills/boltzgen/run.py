"""BoltzGen end-to-end binder generation -> JobSpec (Path B front-end).

Hotspots / binder length / target come from the shared target spec. Replaces
rfdiffusion + proteinmpnn: outputs sequenced, folded designs for the shared tail.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, n=100, protocol="protein", binder_len=None,
          hotspots=None) -> JobSpec:
    tgt = ctx.target or {}
    binder_len = binder_len or tgt.get("binder_len", [60, 120])
    hs = hotspots if hotspots is not None else tgt.get("hotspots", [])
    command = [
        "boltzgen", "design",
        "--target", ctx.target_pdb,
        "--protocol", protocol,
        "--binding-site", ",".join(str(h) for h in (hs or [])),
        "--min-len", str(binder_len[0]), "--max-len", str(binder_len[1]),
        "--num-designs", str(n),
        "--out", ctx.out_dir,
    ]
    return JobSpec(image="boltzgen", command=command, outputs=["*.cif", "*.pdb"],
                   gpus=1, mem_gb=32, timeout_min=240, name="boltzgen")
