"""Build an OpenDDE job with a private working environment.

Review the external tool’s network policy before using confidential inputs.
"""
from __future__ import annotations
import os
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, designs=None, target_seq=None, target_count=1,
          cycle=10, step=200, sample=5, use_msa=True, use_template=False,
          target_msa=None, binder_msa_dir=None, chunk=0, extra=None) -> JobSpec:
    cfg = (ctx.containers or {}).get("opendde", {})
    data = cfg.get("data_root", cfg.get("data", "/opendde_data"))
    binary = cfg.get("binary", "opendde")
    ckpt = cfg.get("checkpoint", f"{data}/checkpoint/opendde.pt")
    out = ctx.out_dir
    tgt = target_seq or (ctx.target or {}).get("target_seq")
    if not tgt:
        raise ValueError("opendde needs target_seq (or target.target_seq)")
    des = designs or os.path.join(ctx.prev_dir, "designs.csv")
    js = f"{out}/opendde_input.json"
    extra_str = " ".join(extra or [])

    env = [
        f"mkdir -p {out}/home {out}/.cache",
        f"export HOME={out}/home",
        f"export XDG_CACHE_HOME={out}/.cache",
        f"export OPENDDE_ROOT_DIR={data}",
        # FAIL LOUDLY rather than silently calling out. `--use_msa true` runs an MSA search for the
        # WHOLE job if ANY protein chain lacks an MSA path, and the default endpoint is the PUBLIC
        # ColabFold API. opendde_prep gives every chain a path (real a3m for the target, a one-row
        # a3m for the de novo binder) so no search should ever be needed; if that stops being true
        # we want an error, not an upload of our designs to a third party.
        "export MMSEQS_SERVICE_HOST_URL=http://127.0.0.1:1",
    ]
    cmds = [
        *env,
        f"python {ctx.skill_dir}/opendde_prep.py --target '{tgt}' --target-count {target_count} "
        f"--designs {des} --out {js}"
        + (f" --target-msa {target_msa}" if target_msa else "")
        + (f" --binder-msa-dir {binder_msa_dir}" if binder_msa_dir else "")
        + (f" --chunk {chunk}" if chunk else ""),
        f"{binary} pred -i {js} -o {out} -n opendde_v1 "
        f"--cycle {cycle} --step {step} --sample {sample} "
        f"--use_msa {str(bool(use_msa)).lower()} --use_template {str(bool(use_template)).lower()} "
        f"--use_rna_msa false --load_checkpoint_path {ckpt} {extra_str}".strip(),
        # A predictor that writes nothing must not look like success: this is the failure shape
        # that produced a green pipeline with zero structures on an earlier challenge.
        f"test \"$(find {out} -name '*.cif' -o -name '*.pdb' | wc -l)\" -gt 0 "
        f"|| {{ echo 'OPENDDE PRODUCED NO STRUCTURES' >&2; exit 1; }}",
    ]
    # The GPU pin is a property of THIS CONTAINER, not of whichever profile happens to be in
    # use: OpenDDE OOMs and runs ~7x slower on an older GPU that lacks usable bf16. The executor falls back to the profile's gpu_type when a spec leaves it
    # None, so relying on the profile would make a hard requirement depend on a coincidence.
    return JobSpec(image="opendde", command=["bash", "-c", " ; ".join(cmds)],
                   outputs=["*.cif", "*.pdb", "*.json"], gpus=1, mem_gb=64,
                   gpu_type=cfg.get("gpu_type"), timeout_min=480, name="opendde")
