"""ColabFold / AF2 prediction -> JobSpec (monomer | complex | af2_initial_guess).

Each mode runs: prep input FASTA -> colabfold_batch -> parse outputs into metrics.json,
via the bundled colabfold_io.py. Provenance (backbone + temperature + sample) is encoded in
every design id and threaded through metrics.json, so survivors keep their identity and their
binder sequence all the way to the multimer step.

monomer : folds each ProteinMPNN binder (first poly-G record per .fa is skipped) and culls by
          plddt_monomer. complex : builds target:binder multimer FASTAs from monomer-gate
          survivors and writes the full PAE for ipSAE.

containers.yaml (key `colabfold`): binary (default colabfold_batch), data (-> --data <dir>,
the params/DB mount), script_af2ig, and for `target_msa`: msa_db, msa_partition, msa_nodelist,
msa_binds, msa_db_fallback, msa_mem_gb_fallback (all optional; pipeline args override them).
The JAX compilation cache lives in $PDA_JAX_CACHE_DIR, else <repo>/outputs/.jax_compilation_cache. Target sequence for the multimer comes from the spec
(`target_seq` or `target_fasta`); otherwise it is read from a backbone's target chain under
/work (so it works even when the container's /data is the ColabFold DB, not your PDBs).
"""
from __future__ import annotations
import glob
import os
import shlex
from core.jobspec import JobSpec, StepContext


JAX_CACHE_DIR = os.environ.get("PDA_JAX_CACHE_DIR") or os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "outputs", ".jax_compilation_cache"))
JAX_CACHE_BIND = f"{JAX_CACHE_DIR}:{JAX_CACHE_DIR}"
_JAX_ENV = {
    "JAX_COMPILATION_CACHE_DIR": JAX_CACHE_DIR,
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "1",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
}




def _nodelist_schedulable(nodelist):
    """True if EVERY node in `nodelist` can currently accept work.

    A drained node is IDLE but unschedulable, so `sinfo` state is what matters, not free CPUs.
    SLURM state flags carry suffixes (`drng`, `mix*`, `alloc$`), hence the prefix/char tests.
    If sinfo cannot be reached we return True and let SLURM queue as before -- degrading to the
    old behaviour is safer than silently abandoning a fast path on a transient error.
    """
    if not nodelist:
        return True
    try:
        import subprocess
        r = subprocess.run(["sinfo", "-h", "-N", "-n", str(nodelist), "-o", "%t"],
                           capture_output=True, text=True, timeout=20)
        states = [x.strip().lower() for x in r.stdout.split() if x.strip()]
        if not states:
            return False                      # node unknown to this cluster
        bad = ("down", "drain", "drng", "fail", "maint", "resv", "unk", "boot", "pow")
        return all(not st.startswith(bad) for st in states)
    except Exception:
        return True

def build(ctx: StepContext, mode="complex", msa_mode="single_sequence", num_recycle=3,
          extra=None, throttle=6, threads=16, msa_mem_gb=256, db_load_mode=0,
          target_msa_step="target_msa", msa_db=None, msa_partition=None,
          msa_nodelist=None, msa_binds=None,
          msa_db_fallback=None, msa_mem_gb_fallback=None,
          msa_binds_fallback=(), msa_require_nodelist=False,
          walltime_min=None, seq_source_step=None, jax_cache=True) -> JobSpec:
    cfg = (ctx.containers or {}).get("colabfold", {})
    tgt = ctx.target or {}
    if jax_cache:                                     # a bind source must exist on the host
        os.makedirs(JAX_CACHE_DIR, exist_ok=True)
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
        outputs, timeout = ["*.pdb", "metrics.json", "monomer_input.fasta"], 360

    elif mode == "target_msa":
        # One colabfold_search over every panel member's TARGET sequence -> <member>.a3m.
        search = cfg.get("search_binary", "colabfold_search")
        msa_partition = msa_partition or cfg.get("msa_partition")
        msa_nodelist = msa_nodelist or cfg.get("msa_nodelist")
        msa_binds = tuple(msa_binds if msa_binds is not None else cfg.get("msa_binds", ()))
        msa_db_fallback = msa_db_fallback or cfg.get("msa_db_fallback")
        msa_mem_gb_fallback = msa_mem_gb_fallback or cfg.get("msa_mem_gb_fallback", msa_mem_gb)
        _node_ok = _nodelist_schedulable(msa_nodelist)
        if msa_nodelist and not _node_ok and not msa_require_nodelist:
            print(f"colabfold[target_msa]: {msa_nodelist} is not schedulable -- falling back to "
                  f"the shared DB {msa_db_fallback} with {msa_mem_gb_fallback}G and no nodelist. "
                  f"Set msa_require_nodelist=True to wait for the node instead.")
            msa_nodelist = None
            msa_binds = tuple(msa_binds_fallback)
            msa_mem_gb = msa_mem_gb_fallback
            db = msa_db_fallback or msa_db or cfg.get("msa_db") or data or "/data"
        else:
            db = msa_db or cfg.get("msa_db") or data or "/data"
        members = _panel_members(tgt)
        csv = f"{out}/search_input.csv"
        rows = []
        for m in members:
            reg = f" --region {m['region']}" if m.get("region") else ""
            rows.append(f"python {io} target-csv --pdb {m['pdb']} --chain "
                        f"{m.get('chain', 'A')}{reg} --id {m['id']} --append {csv}")
        # Idempotent: if every member's a3m is already present (e.g. pre-generated outside
        # the campaign to overlap the search with backbone generation, since run_pipeline is
        # sequential and blocking) then skip the search entirely. A target alignment does not
        # depend on the designs, so recomputing it is pure waste.
        have = " && ".join(f"[ -s {out}/{m['id']}.a3m ]" for m in members)
        guard = (f"mkdir -p {out} ; if {have}; then "
                 f"echo 'target_msa: reusing existing a3m for "
                 f"{', '.join(m['id'] for m in members)}'; exit 0; fi")
        cmds = [guard, f": > {csv}", f'echo "id,sequence" >> {csv}'] + rows + [
            f"{search} --db-load-mode {db_load_mode} --threads {threads} "
            f"--mmseqs mmseqs {csv} {db} {out}",
        ]
        outputs, timeout = ["*.a3m", "search_input.csv"], 720
        return JobSpec(image="colabfold", command=["bash", "-c", " ; ".join(cmds)],
                       outputs=outputs, gpus=0, cpus=threads, mem_gb=msa_mem_gb,
                       timeout_min=timeout, walltime_min=timeout,
                       partition=msa_partition, nodelist=msa_nodelist,
                       extra_binds=list(msa_binds), name="colabfold_target_msa")

    elif mode == "af2_initial_guess":
        script = cfg.get("script_af2ig", "/app/dl_binder_design/af2_initial_guess/predict.py")
        cmds = [f"python {script} -pdbdir {prev} -outpdbdir {out} "
                f"-scorefilename {out}/metrics.json {extra_str}".strip()]
        outputs, timeout = ["*.pdb", "metrics.json"], 240

    else:  # complex (multimer) — one task per panel member
        members = _panel_members(tgt)
        # A stage-2 refold takes its survivors from a GATE, whose rows carry interface metrics
        # but not the binder sequence (only parse-monomer output does). `seq_source_step` names
        # the step to recover sequences from by design id.
        seq_flag = ""
        if seq_source_step:
            seq_flag = (f"--seq-source {os.path.join(ctx.run_dir, seq_source_step, 'metrics.json')} ")
        tasks = []
        for m in members:
            mdir = out if len(members) == 1 else f"{out}/{m['id']}"
            fasta = f"{mdir}/complex_input.fasta"
            tflag = _target_flag(ctx, tgt, m)
            # The TARGET gets its alignment from the target_msa step; the de novo binder gets
            # none. Folding the a3m (not the FASTA) is what carries the MSA into AF2 --
            # `--msa-mode single_sequence` on this target yields pLDDT ~32 / pTM ~0.2, i.e.
            # no fold, which would silently invalidate every interface metric downstream.
            a3m_dir = f"{mdir}/a3m"
            tgt_a3m = os.path.join(ctx.run_dir, target_msa_step, f"{m['id']}.a3m")
            tasks.append(["bash", "-c", " ; ".join([
                f"mkdir -p {mdir}",
                f"python {io} prep-complex --survivors {prev}/metrics.json {tflag} "
                f"{seq_flag}--out {fasta}",
                f"python {io} complex-a3m --fasta {fasta} --outdir {a3m_dir} "
                f"--target-a3m {tgt_a3m}",
                (f"{binary} --num-recycle {num_recycle} "
                 f"{data_flag}{extra_str} {a3m_dir} {mdir}").strip(),
                f"python {io} parse-complex --indir {mdir} --out {mdir}/metrics.json "
                f"--member {m['id']} --role {m['role']}",
            ])])
        outputs = ["*.pdb", "*predicted_aligned_error*.json", "*_scores_rank_*.json",
                   "a3m/*.a3m",
                   "metrics.json", "complex_input.fasta",
                   "*/metrics.json"]                       # per-member, when fanned out
        wall = walltime_min or 720
        gpu_env = dict(_JAX_ENV) if jax_cache else {}
        gpu_binds = [JAX_CACHE_BIND] if jax_cache else []
        return JobSpec(image="colabfold", tasks=tasks, outputs=outputs, gpus=1,
                       mem_gb=32, walltime_min=wall, timeout_min=wall, env=gpu_env,
                       extra_binds=gpu_binds,
                       throttle=throttle, name="colabfold_complex")

    timeout = walltime_min or timeout                 # pipeline override wins
    return JobSpec(image="colabfold", command=["bash", "-c", " ; ".join(cmds)],
                   outputs=outputs, gpus=1, mem_gb=32, timeout_min=timeout,
                   walltime_min=timeout, env=dict(_JAX_ENV) if jax_cache else {},
                   extra_binds=[JAX_CACHE_BIND] if jax_cache else [],
                   name=f"colabfold_{mode}")


def _panel_members(tgt: dict) -> list[dict]:
    """Panel members to predict against; falls back to the single legacy target."""
    panel = tgt.get("panel")
    if panel:
        return [dict(m) for m in panel]
    return [{"id": "primary", "role": "positive",
             "pdb": tgt.get("target_pdb"), "chain": tgt.get("target_chain", "A")}]


def _target_flag(ctx: StepContext, tgt: dict, member: dict) -> str:
    """How colabfold_io should obtain THIS member's target sequence.

    Per-member sequence overrides win; otherwise read the member's own PDB chain. The
    legacy backbone fallback applies only to the single-target case — with a real panel,
    reading the target from a backbone would hand every member the same sequence, which
    would silently turn a cross-reactivity screen into N copies of one prediction.
    """
    if member.get("target_seq"):
        return f"--target-seq {shlex.quote(member['target_seq'])}"
    if member.get("target_fasta"):
        return f"--target-fasta {member['target_fasta']}"
    if member["id"] == "primary" and not tgt.get("panel"):
        if tgt.get("target_seq"):
            return f"--target-seq {shlex.quote(tgt['target_seq'])}"
        if tgt.get("target_fasta"):
            return f"--target-fasta {tgt['target_fasta']}"
        bbs = sorted(glob.glob(os.path.join(ctx.run_dir, "backbones", "*.pdb")))
        src = bbs[0] if bbs else ctx.target_pdb
        return f"--target-pdb {src} --target-chain {tgt.get('target_chain', 'A')}"
    reg = f" --target-region {member['region']}" if member.get("region") else ""
    return (f"--target-pdb {member['pdb']} "
            f"--target-chain {member.get('chain', 'A')}{reg}")
