"""ProteinMPNN sequence design -> JobSpec.

Designs the BINDER chain (target fixed) — `design_chains` defaults to the spec's
`binder_chain`. `temps` may be a list; the job loops, writing temp_<T>/ subfolders
(matching the common multi-temperature sweep). Tunables: temps, num_seq_per_bb,
batch_size, save_score, model_name, design_chains, extra. Scripts from containers.yaml
(`script_vanilla`, `script_dlbd`).

NOTE: stock protein_mpnn_run.py reads a single --pdb_path; for a directory of survivors
you typically parse_multiple_chains.py first or loop per file. The command below passes the
upstream directory and the design flags; adapt the input flag to your MPNN build via `extra`.
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, mode="vanilla", temps=(0.1,), num_seq_per_bb=8,
          batch_size=1, save_score=1, model_name="v_48_020",
          design_chains=None, extra=None) -> JobSpec:
    cfg = (ctx.containers or {}).get("proteinmpnn", {})
    tgt = ctx.target or {}
    design_chains = design_chains or tgt.get("binder_chain", "B")
    temps = list(temps) if isinstance(temps, (list, tuple)) else [temps]
    extra_str = " ".join(extra or [])

    if mode == "dl_binder_design":
        script = cfg.get("script_dlbd", "/app/dl_binder_design/mpnn_fr/dl_interface_design.py")
        runs = [f"python {script} -pdbdir {ctx.prev_dir} -outpdbdir {ctx.out_dir}/temp_{T} "
                f"-seqs_per_struct {num_seq_per_bb} -temperature {T} {extra_str}".strip()
                for T in temps]
    else:  # vanilla
        script = cfg.get("script_vanilla", "/app/ProteinMPNN/protein_mpnn_run.py")
        runs = [f"python {script} --pdb_folder {ctx.prev_dir} --out_folder {ctx.out_dir}/temp_{T} "
                f"--num_seq_per_target {num_seq_per_bb} --sampling_temp {T} "
                f"--pdb_path_chains {design_chains} --batch_size {batch_size} "
                f"--save_score {save_score} --model_name {model_name} {extra_str}".strip()
                for T in temps]
    command = ["bash", "-lc", " ; ".join(f"mkdir -p {ctx.out_dir}/temp_{T}" for T in temps)
               + " ; " + " ; ".join(runs)]
    return JobSpec(image="proteinmpnn", command=command, outputs=["*.fa", "*.pdb"],
                   gpus=1, mem_gb=16, timeout_min=60, name=f"proteinmpnn_{mode}")
