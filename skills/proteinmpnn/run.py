"""Build ProteinMPNN jobs from a prior survivor list or a set of input files."""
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
          design_chains=None, extra=None, omit_AA_jsonl=None,
          survivors_step=None) -> JobSpec:
    """Build the sequence step, optionally accepting a per-structure constraint file."""
    # An unrecognised mode used to fall through to vanilla silently, so `mode="soluable"`
    # would run the WRONG WEIGHTS and produce a confident, plausible, untraceable result.
    STOCK = ("vanilla", "soluble")          # both use protein_mpnn_run.py
    if mode not in STOCK + ("dl_binder_design",):
        raise ValueError(
            f"proteinmpnn: unknown mode {mode!r}. Expected one of "
            f"{STOCK + ('dl_binder_design',)}. Refusing rather than defaulting to vanilla: "
            f"a typo here silently designs with the wrong model and nothing downstream "
            f"can tell.")
    cfg = (ctx.containers or {}).get("proteinmpnn", {})
    tgt = ctx.target or {}
    design_chains = design_chains or tgt.get("binder_chain", "B")
    temps = list(temps) if isinstance(temps, (list, tuple)) else [temps]
    extra_str = " ".join(extra or [])
    if omit_AA_jsonl:
        if mode not in STOCK:
            raise ValueError(f"omit_AA_jsonl is only wired for modes {STOCK} "
                             f"(dl_binder_design uses a different entry point)")
        if str(omit_AA_jsonl) == "auto":
            # produced by the his_switch step earlier in the run
            omit_AA_jsonl = os.path.join(ctx.run_dir, "his_switch", "omit_AA.jsonl")
            if not os.path.exists(omit_AA_jsonl):
                raise FileNotFoundError(
                    f"omit_AA_jsonl: auto but {omit_AA_jsonl} does not exist. The his_switch "
                    f"step must run before sequences. Refusing to design without the pH "
                    f"switch — that silently drops the highest-scoring objective.")
        extra_str = (extra_str + f" --omit_AA_jsonl {shlex.quote(str(omit_AA_jsonl))}").strip()
    out = ctx.out_dir
    # `survivors_step` names the step holding keep_pilot.txt explicitly. Needed because the
    # immediately-preceding step is no longer necessarily pilot_filter: inserting `his_switch`
    # between them made prev_dir point at his_switch, `_survivors` found no keep_pilot.txt and
    # no *.pdb, and this step emitted `bash -c true` -- exiting 0 having designed NOTHING,
    # writing a success manifest, and letting the pipeline carry on. Seen 2026-09-30.
    src = os.path.join(ctx.run_dir, survivors_step) if survivors_step else ctx.prev_dir
    pdbs = _survivors(src)
    if not pdbs:
        raise ValueError(
            f"proteinmpnn: no survivor backbones found in {src}. Expected keep_pilot.txt or "
            f"*.pdb. Refusing to run: designing zero sequences would exit 0 and look like "
            f"success. Point `survivors_step` at the step that holds keep_pilot.txt.")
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
    else:  # vanilla / soluble: one --pdb_path per survivor
        script = cfg.get("script_vanilla", "/opt/ProteinMPNN/protein_mpnn_run.py")
        if mode == "soluble":
            # loads /opt/ProteinMPNN/soluble_model_weights/<model_name>.pt instead of
            # vanilla_model_weights/. model_name is still honoured by the runner.
            extra_str = (extra_str + " --use_soluble_model").strip()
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
