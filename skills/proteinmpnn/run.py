"""ProteinMPNN sequence design (target fixed) -> JobSpec.

Two modes because the user's setup is a mix:
  dl_binder_design : ProteinMPNN-FastRelax wrapper (binder-tuned, default)
  vanilla          : stock protein_mpnn_run.py
TODO: confirm the exact in-container script paths against your .sif layout.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, mode="dl_binder_design", seqs_per_bb=8, temp=0.1,
          target_chain="A") -> JobSpec:
    if mode == "dl_binder_design":
        command = [
            "python", "/app/dl_binder_design/mpnn_fr/dl_interface_design.py",
            "-pdbdir", ctx.prev_dir,
            "-outpdbdir", ctx.out_dir,
            "-seqs_per_struct", str(seqs_per_bb),
            "-temperature", str(temp),
        ]
    else:  # vanilla
        command = [
            "python", "/app/ProteinMPNN/protein_mpnn_run.py",
            "--pdb_folder", ctx.prev_dir,
            "--out_folder", ctx.out_dir,
            "--num_seq_per_target", str(seqs_per_bb),
            "--sampling_temp", str(temp),
            "--pdb_path_chains", target_chain,   # fix the target chain
        ]
    return JobSpec(image="proteinmpnn", command=command, outputs=["seqs_*.fa", "*.pdb"],
                   gpus=1, mem_gb=16, timeout_min=60, name=f"proteinmpnn_{mode}")
