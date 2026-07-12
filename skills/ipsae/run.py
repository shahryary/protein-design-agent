"""Run DunbrackLab/IPSAE on the Boltz predictions -> metrics.json (ipsae, pdockq2, lis, iptm).

Drives the bundled ipsae_run.py, which finds each prediction's pae_*_model_0.npz +
*_model_0.cif + confidence_*_model_0.json and runs ipsae.py with the given cutoffs
(ColabFold uses 15 15, Boltz 10 10). The ipsae.py path is image-specific -> set it in
containers.yaml (key `ipsae`: `script`).
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, source="boltz", pae_cutoff=None, dist_cutoff=None) -> JobSpec:
    cfg = (ctx.containers or {}).get("ipsae", {})
    # Default to the IPSAE clone bundled in this skill folder (mounted at /skill), so no
    # dedicated image is needed — just an image with numpy. Override with an in-container
    # path via containers.yaml `ipsae.script` if you installed IPSAE elsewhere.
    script = cfg.get("script") or f"{ctx.skill_dir}/IPSAE/ipsae.py"
    pae = str(pae_cutoff if pae_cutoff is not None else (10 if source == "boltz" else 15))
    dist = str(dist_cutoff if dist_cutoff is not None else (10 if source == "boltz" else 15))
    command = ["python", f"{ctx.skill_dir}/ipsae_run.py",
               "--indir", ctx.prev_dir, "--outdir", ctx.out_dir,
               "--ipsae", script, "--pae", pae, "--dist", dist]
    return JobSpec(image="ipsae", command=command, outputs=["metrics.json"],
                   gpus=0, mem_gb=8, timeout_min=60, name=f"ipsae_{source}")
