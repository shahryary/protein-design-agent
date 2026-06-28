"""ProteinMPNN sequence design -> JobSpec.

Designs the BINDER chain (target fixed); `design_chains` defaults to the spec's binder_chain.

Survivors are resolved at BUILD time (not via an in-container shell test, which proved
fragile): we read pilot_filter's keep_pilot.txt (one pdb path per line) directly, falling
back to *.pdb in the input dir. The explicit absolute paths (under the bound run_dir) are
baked into the command, so there is no runtime dependence on a file being visible in-container.

Stock protein_mpnn_run.py takes a SINGLE --pdb_path, so vanilla mode emits one call per
survivor × temperature, accumulating sequences in temp_<T>/seqs/. dl_binder_design mode
stages survivors into one dir and uses -pdbdir. Tunables: temps, num_seq_per_bb, batch_size,
save_score, model_name, design_chains, extra. Scripts from containers.yaml.
"""
from __future__ import annotations
import glob
import os
import shlex
from core.jobspec import JobSpec, StepContext


def _survivors(prev_dir: str | None) -> list[str]:
    if not prev_dir:
        return []
    keep = os.path.join(prev_dir, "keep_pilot.txt")
    if os.path.exists(keep):
        return [ln.strip() for ln in open(keep) if ln.strip()]
    return sorted(glob.glob(os.path.join(prev_dir, "*.pdb")))   # fallback (e.g. no pilot step)


def build(ctx: StepContext, mode="vanilla", temps=(0.1,), num_seq_per_bb=8,
          batch_size=1, save_score=1, model_name="v_48_020",
          design_chains=None, extra=None) -> JobSpec:
    cfg = (ctx.containers or {}).get("proteinmpnn", {})
    tgt = ctx.target or {}
    design_chains = design_chains or tgt.get("binder_chain", "B")
    temps = list(temps) if isinstance(temps, (list, tuple)) else [temps]
    extra_str = " ".join(extra or [])
    out = ctx.out_dir
    pdbs = _survivors(ctx.prev_dir)
    q = shlex.quote

    cmds: list[str] = []
    if mode == "dl_binder_design":
        script = cfg.get("script_dlbd", "/app/dl_binder_design/mpnn_fr/dl_interface_design.py")
        cmds.append(f"mkdir -p {out}/_survivors")
        for p in pdbs:
            cmds.append(f"cp {q(p)} {out}/_survivors/")
        for T in temps:
            cmds.append(f"mkdir -p {out}/temp_{T}")
            cmds.append(f"python {script} -pdbdir {out}/_survivors -outpdbdir {out}/temp_{T} "
                        f"-seqs_per_struct {num_seq_per_bb} -temperature {T} {extra_str}".strip())
    else:  # vanilla: one --pdb_path per survivor
        script = cfg.get("script_vanilla", "/opt/ProteinMPNN/protein_mpnn_run.py")
        for T in temps:
            cmds.append(f"mkdir -p {out}/temp_{T}")
            for p in pdbs:
                cmds.append(f"python {script} --pdb_path {q(p)} --pdb_path_chains {design_chains} "
                            f"--out_folder {out}/temp_{T} --num_seq_per_target {num_seq_per_bb} "
                            f"--sampling_temp {T} --batch_size {batch_size} "
                            f"--save_score {save_score} --model_name {model_name} {extra_str}".strip())

    command = ["bash", "-c", " ; ".join(cmds) if cmds else "true"]
    return JobSpec(image="proteinmpnn", command=command,
                   outputs=["temp_*/seqs/*.fa", "temp_*/*.pdb"],
                   gpus=1, mem_gb=16, timeout_min=120, name=f"proteinmpnn_{mode}")
