"""ColabFold / AF2 prediction -> JobSpec, in three modes.

  monomer          : fold the binder alone (single-sequence) for the cheap pre-cull.
  complex          : full multimer prediction; WRITES THE PAE JSON that ipSAE needs.
  af2_initial_guess: dl_binder_design fast complex path (summary scores only — no
                     full PAE matrix, so NOT usable upstream of the ipSAE step).

TODO: confirm in-container script paths and the PAE/score filenames for your .sif.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, mode="complex") -> JobSpec:
    if mode == "monomer":
        # binder-only, no MSA: fast foldability cull before the expensive complex step
        command = [
            "colabfold_batch", "--msa-mode", "single_sequence", "--num-recycle", "3",
            ctx.prev_dir, ctx.out_dir,
        ]
        outputs = ["*.pdb", "*_scores*.json", "metrics.json"]
        timeout = 90
    elif mode == "af2_initial_guess":
        command = [
            "python", "/app/dl_binder_design/af2_initial_guess/predict.py",
            "-pdbdir", ctx.prev_dir, "-outpdbdir", ctx.out_dir,
            "-scorefilename", f"{ctx.out_dir}/metrics.json",
        ]
        outputs = ["*.pdb", "metrics.json"]
        timeout = 240
    else:  # complex (default) — emits full PAE json for ipSAE
        command = [
            "colabfold_batch", "--num-recycle", "3", "--save-pair-representations",
            ctx.prev_dir, ctx.out_dir,
        ]
        outputs = ["*.pdb", "*predicted_aligned_error*.json", "*_scores*.json", "metrics.json"]
        timeout = 240
    return JobSpec(image="colabfold", command=command, outputs=outputs,
                   gpus=1, mem_gb=32, timeout_min=timeout, name=f"colabfold_{mode}")
