"""BoltzGen end-to-end binder generation -> JobSpec (Path B front-end).

Matches the real CLI: `boltzgen run <target.yaml> --output ... --protocol ... --cache ...
--moldir ... --num_designs N --design_checkpoints ... --inverse_fold_checkpoint ...
--folding_checkpoint ...`. Checkpoints/cache/moldir come from containers.yaml (key
`boltzgen`); protocol/n are args; `extra` is appended verbatim.

The BoltzGen target.yaml describes the target + binding constraints; provide its path via
the target spec key `boltzgen_target_yaml` (TODO: generate one from the spec automatically).
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, n=2, protocol="protein-anything", extra=None) -> JobSpec:
    tgt = ctx.target or {}
    cfg = (ctx.containers or {}).get("boltzgen", {})
    binary = cfg.get("binary", "boltzgen")
    cache = cfg.get("cache", "/model")
    moldir = cfg.get("moldir", "/model/mols")
    design_ckpt = cfg.get("design_ckpt", "/model/boltzgen1_diverse.ckpt")
    ifold_ckpt = cfg.get("ifold_ckpt", "/model/boltzgen1_ifold.ckpt")
    folding_ckpt = cfg.get("folding_ckpt", "/model/boltz2_conf_final.ckpt")
    target_yaml = tgt.get("boltzgen_target_yaml", f"{ctx.out_dir}/target.yaml")
    extra_str = " ".join(extra or [])
    inner = (f"{binary} run {target_yaml} --output {ctx.out_dir} --protocol {protocol} "
             f"--cache {cache} --moldir {moldir} --num_designs {n} "
             f"--design_checkpoints {design_ckpt} --inverse_fold_checkpoint {ifold_ckpt} "
             f"--folding_checkpoint {folding_ckpt} {extra_str}").strip()
    return JobSpec(image="boltzgen", command=["bash", "-lc", inner],
                   outputs=["*.cif", "*.pdb"], gpus=1, mem_gb=32, timeout_min=240,
                   name="boltzgen")
