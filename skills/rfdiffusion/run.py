"""RFdiffusion binder backbone generation -> JobSpec.

Fan-out: `n` designs are split across `seeds` independent array tasks, so a
1000-backbone run occupies many GPUs instead of one. Each task gets its own seed
AND its own output prefix, which is what keeps the designs distinct — reusing a
seed across tasks would regenerate identical backbones.

Tunable via the pipeline step's `args`:
    n            total designs across all tasks
    seeds        number of parallel array tasks (each a distinct seed)
    seed0        first seed; task i uses seed0 + i
    noise_ca / noise_frame   denoiser noise (0.0 = fidelity, 0.25 = diversity)
    contig       full contig string, overrides the target spec
    hotspots     overrides the target spec
    extra        raw Hydra overrides appended verbatim

Container paths (containers.yaml key `rfdiffusion`): script, model_dir
(-> inference.model_directory_path) or ckpt (-> inference.ckpt_override_path),
schedule_dir (-> +inference.schedule_directory_path).

Target spec supplies: target_chain, binder_len, hotspots, and either `contig`
(verbatim) or `target_range` (e.g. "176-602") to build [A176-602/0 lo-hi].
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, n=100, seeds=4, seed0=0, noise_ca=0.0, noise_frame=0.0,
          contig=None, hotspots=None, extra=None, gpus=1, mem_gb=32,
          walltime_min=720, throttle=6) -> JobSpec:
    tgt = ctx.target or {}
    cfg = (ctx.containers or {}).get("rfdiffusion", {})
    script = cfg.get("script", "/opt/RFdiffusion/scripts/run_inference.py")
    target_chain = tgt.get("target_chain", "A")
    binder_len = tgt.get("binder_len", [60, 120])

    contig = contig or tgt.get("contig")
    if not contig:
        tr = tgt.get("target_range")                        # e.g. "176-602"
        target_part = f"{target_chain}{tr}" if tr else f"{target_chain}1-999"
        contig = f"[{target_part}/0 {binder_len[0]}-{binder_len[1]}]"

    raw = hotspots if hotspots is not None else tgt.get("hotspots", [])
    hs = [h if str(h)[:1].isalpha() else f"{target_chain}{h}" for h in (raw or [])]

    seeds = max(1, int(seeds))
    # spread n across the tasks; the remainder goes to the first tasks
    base, rem = divmod(int(n), seeds)
    per_task = [base + (1 if i < rem else 0) for i in range(seeds)]

    tasks: list[list[str]] = []
    for i, n_i in enumerate(per_task):
        if n_i == 0:
            continue
        cmd = ["python", script,
               f"inference.output_prefix={ctx.out_dir}/bb_s{seed0 + i}",
               f"inference.input_pdb={ctx.target_pdb}",
               f"contigmap.contigs={contig}",
               f"ppi.hotspot_res=[{','.join(hs)}]",
               f"inference.num_designs={n_i}",
               f"denoiser.noise_scale_ca={noise_ca}",
               f"denoiser.noise_scale_frame={noise_frame}",
               f"+inference.seed={seed0 + i}"]
        if cfg.get("model_dir"):
            cmd.append(f"inference.model_directory_path={cfg['model_dir']}")
        elif cfg.get("ckpt"):
            cmd.append(f"inference.ckpt_override_path={cfg['ckpt']}")
        if cfg.get("schedule_dir"):
            cmd.append(f"+inference.schedule_directory_path={cfg['schedule_dir']}")
        cmd += list(extra or [])
        tasks.append(cmd)

    return JobSpec(image="rfdiffusion", tasks=tasks, outputs=["bb_*.pdb"],
                   gpus=gpus, cpus=2, mem_gb=mem_gb, walltime_min=walltime_min,
                   timeout_min=walltime_min, throttle=throttle, name="rfdiff")
