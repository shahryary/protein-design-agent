"""ColabFold / AF2 prediction -> JobSpec (monomer | complex | af2_initial_guess).

Each mode runs: prep input FASTA -> colabfold_batch -> parse outputs into metrics.json,
via the bundled colabfold_io.py. Provenance (backbone + temperature + sample) is encoded in
every design id and threaded through metrics.json, so survivors keep their identity and their
binder sequence all the way to the multimer step.

monomer : folds each ProteinMPNN binder (first poly-G record per .fa is skipped) and culls by
          plddt_monomer. complex : builds target:binder multimer FASTAs from monomer-gate
          survivors and writes the full PAE for ipSAE.

containers.yaml (key `colabfold`): binary (default colabfold_batch), data (-> --data <dir>,
the params/DB mount), script_af2ig. Target sequence for the multimer comes from the spec
(`target_seq` or `target_fasta`); otherwise it is read from a backbone's target chain under
/work (so it works even when the container's /data is the ColabFold DB, not your PDBs).
"""
from __future__ import annotations
import glob
import os
import shlex
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, mode="complex", msa_mode="single_sequence", num_recycle=3,
          extra=None) -> JobSpec:
    cfg = (ctx.containers or {}).get("colabfold", {})
    tgt = ctx.target or {}
    binary = cfg.get("binary", "colabfold_batch")
    data = cfg.get("data")                                  # e.g. /data -> --data /data
    io = f"{ctx.skill_dir}/colabfold_io.py"
    out, prev = ctx.out_dir, ctx.prev_dir
    data_flag = (f"--data {data} " if data else "")
    extra_str = " ".join(extra or [])

    if mode == "monomer":
        fasta = f"{out}/monomer_input.fasta"
        cmds = [
            f"python {io} prep-monomer --indir {prev} --out {fasta}",
            f"{binary} --msa-mode {msa_mode} --num-recycle {num_recycle} {data_flag}{extra_str} "
            f"{fasta} {out}".strip(),
            f"python {io} parse-monomer --indir {out} --fasta {fasta} --out {out}/metrics.json",
        ]
        outputs, timeout = ["*.pdb", "metrics.json", "monomer_input.fasta"], 120

    elif mode == "af2_initial_guess":
        script = cfg.get("script_af2ig", "/app/dl_binder_design/af2_initial_guess/predict.py")
        cmds = [f"python {script} -pdbdir {prev} -outpdbdir {out} "
                f"-scorefilename {out}/metrics.json {extra_str}".strip()]
        outputs, timeout = ["*.pdb", "metrics.json"], 240

    else:  # complex (multimer)
        fasta = f"{out}/complex_input.fasta"
        if tgt.get("target_seq"):
            tflag = f"--target-seq {shlex.quote(tgt['target_seq'])}"
        elif tgt.get("target_fasta"):
            tflag = f"--target-fasta {tgt['target_fasta']}"
        else:                                               # read target chain from a backbone
            bbs = sorted(glob.glob(os.path.join(ctx.run_dir, "backbones", "*.pdb")))
            src = bbs[0] if bbs else ctx.target_pdb
            tflag = f"--target-pdb {src} --target-chain {tgt.get('target_chain','A')}"
        cmds = [
            f"python {io} prep-complex --survivors {prev}/metrics.json {tflag} --out {fasta}",
            f"{binary} --msa-mode {msa_mode} --num-recycle {num_recycle} {data_flag}{extra_str} "
            f"{fasta} {out}".strip(),
            f"python {io} parse-complex --indir {out} --out {out}/metrics.json",
        ]
        outputs = ["*.pdb", "*predicted_aligned_error*.json", "*_scores_rank_*.json",
                   "metrics.json", "complex_input.fasta"]
        timeout = 240

    return JobSpec(image="colabfold", command=["bash", "-c", " ; ".join(cmds)],
                   outputs=outputs, gpus=1, mem_gb=32, timeout_min=timeout,
                   name=f"colabfold_{mode}")
