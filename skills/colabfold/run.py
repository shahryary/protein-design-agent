"""ColabFold / AF2 prediction -> JobSpec (monomer | complex | af2_initial_guess).

Paths from containers.yaml (key `colabfold`): `binary` (default colabfold_batch) and
`script_af2ig` (dl_binder_design predict.py). `complex` writes the full PAE json for ipSAE.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, mode="complex") -> JobSpec:
    cfg = (ctx.containers or {}).get("colabfold", {})
    binary = cfg.get("binary", "colabfold_batch")
    if mode == "monomer":
        command = [binary, "--msa-mode", "single_sequence", "--num-recycle", "3",
                   ctx.prev_dir, ctx.out_dir]
        outputs, timeout = ["*.pdb", "*_scores*.json", "metrics.json"], 90
    elif mode == "af2_initial_guess":
        script = cfg.get("script_af2ig", "/app/dl_binder_design/af2_initial_guess/predict.py")
        command = ["python", script, "-pdbdir", ctx.prev_dir, "-outpdbdir", ctx.out_dir,
                   "-scorefilename", f"{ctx.out_dir}/metrics.json"]
        outputs, timeout = ["*.pdb", "metrics.json"], 240
    else:  # complex
        command = [binary, "--num-recycle", "3", "--save-pair-representations",
                   ctx.prev_dir, ctx.out_dir]
        outputs = ["*.pdb", "*predicted_aligned_error*.json", "*_scores*.json", "metrics.json"]
        timeout = 240
    return JobSpec(image="colabfold", command=command, outputs=outputs,
                   gpus=1, mem_gb=32, timeout_min=timeout, name=f"colabfold_{mode}")
