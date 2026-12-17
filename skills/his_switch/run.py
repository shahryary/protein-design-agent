"""Build a job for optional position constraints. Target annotations are required."""
from __future__ import annotations
import os
from core.jobspec import JobSpec, StepContext

SCRIPT = "his_switch_positions.py"


def build(ctx: StepContext, n_his=3, dmin=3.5, dmax=7.0, min_cos=0.30,
          burial_radius=10.0, max_neighbors=16, max_target_neighbors=99,
          backbones_step="backbones") -> JobSpec:
    tgt = ctx.target or {}
    carbox = tgt.get("switch_carboxylates")
    if not carbox:
        raise ValueError(
            "his_switch requires switch_carboxylates in the target specification.")
    if isinstance(carbox, (list, tuple)):
        carbox = ",".join(str(c) for c in carbox)

    target_pdb = tgt.get("target_pdb")
    if not target_pdb:
        raise ValueError("his_switch: no target_pdb on the spec")

    # ctx.skill_dir is bind-mounted at /skill, so the executor rewrites this to a path the
    # container can actually see.
    script = os.path.join(ctx.skill_dir, SCRIPT)
    # Backbones, not pilot survivors: the omit dict must contain an entry for EVERY structure
    # the MPNN step may process or ProteinMPNN raises KeyError on lookup. The step is pure
    # CPU geometry, so covering all of them costs nothing.
    backbones = os.path.join(ctx.run_dir, backbones_step)

    argv = ["python", script,
            "--backbones", backbones,
            "--target-pdb", target_pdb,
            "--carboxylates", carbox,
            "--n-his", str(n_his),
            "--dmin", str(dmin), "--dmax", str(dmax),
            "--min-cos", str(min_cos),
            "--burial-radius", str(burial_radius),
            "--max-neighbors", str(max_neighbors),
            "--max-target-neighbors", str(max_target_neighbors),
            "--out-dir", ctx.out_dir]
    return JobSpec(image="pilot", command=argv,
                   outputs=["omit_AA.jsonl", "his_switch.tsv"],
                   gpus=0, mem_gb=8, timeout_min=60, name="his_switch")
