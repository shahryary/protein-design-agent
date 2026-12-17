"""Boltz-2 orthogonal co-fold of the surviving complexes -> JobSpec.

Boltz needs FASTA/YAML input (not PDB), so we first build per-survivor target:binder FASTAs
(boltz_prep.py) from the ColabFold complex_input.fasta, then run `boltz predict`. The
writable-cache env block (NUMBA/MPL/HOME/TRITON/XDG/TORCHINDUCTOR under the step dir) keeps
Boltz caches writable. Paths from containers.yaml (key `boltz2`): binary,
cache (model dir). Tunables: recycling_steps, diffusion_samples, msa, extra.

NOTE: the Boltz MSA field defaults to `empty` (single-sequence). Set `msa` (or add
--use_msa_server via `extra`) to match how your Boltz build expects MSAs.
"""
from __future__ import annotations
import os
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, recycling_steps=3, diffusion_samples=1, msa="empty",
          target_msa=None, binder_msa=None,
          extra=None) -> JobSpec:
    cfg = (ctx.containers or {}).get("boltz2", {})
    # The target's MSA may be supplied per-run (args) or carried on the target
    # spec (`target_msa:`), which is where a panel member's a3m naturally lives.
    tmsa = target_msa or (ctx.target or {}).get("target_msa")
    binary = cfg.get("binary", "boltz")
    cache = cfg.get("cache", "/model")
    out = ctx.out_dir
    inputs = f"{out}/boltz_inputs"
    complex_fasta = os.path.join(ctx.run_dir, "predict_complex", "complex_input.fasta")
    extra_str = " ".join(extra or [])

    env = [
        f"export WORKDIR={out}",
        f"mkdir -p {out}/.numba_cache {out}/.mplconfig {out}/.triton {out}/.cache "
        f"{out}/.torch_inductor {out}/home",
        f"export NUMBA_CACHE_DIR={out}/.numba_cache",
        f"export MPLCONFIGDIR={out}/.mplconfig",
        f"export HOME={out}/home",
        f"export TRITON_CACHE_DIR={out}/.triton",
        f"export XDG_CACHE_HOME={out}/.cache",
        f"export TORCHINDUCTOR_CACHE_DIR={out}/.torch_inductor",
    ]
    cmds = [
        f"python {ctx.skill_dir}/boltz_prep.py --survivors {ctx.prev_dir}/metrics.json "
        f"--complex-fasta {complex_fasta} --outdir {inputs} --msa {msa}"
        + (f" --target-msa {tmsa}" if tmsa else "")
        + (f" --binder-msa {binder_msa}" if binder_msa else ""),
        *env,
        f"{binary} predict {inputs} --accelerator gpu --recycling_steps {recycling_steps} "
        f"--diffusion_samples {diffusion_samples} --output_format mmcif --out_dir {out} "
        f"--cache {cache} {extra_str}".strip(),
    ]
    return JobSpec(image="boltz2", command=["bash", "-c", " ; ".join(cmds)],
                   outputs=["*.cif", "*.npz"], gpus=1, mem_gb=32, timeout_min=240, name="boltz2")
