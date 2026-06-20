"""RFdiffusion binder backbone generation -> JobSpec.

Tunable params (pipeline step `args`): n, noise_ca, noise_frame, seed, contig, hotspots, extra.
Container paths (containers.yaml key `rfdiffusion`): script, model_dir (-> model_directory_path)
or ckpt (-> ckpt_override_path), schedule_dir (-> +schedule_directory_path).
Target spec supplies: target_chain, binder_len, hotspots, and either `contig` (verbatim) or
`target_range` (e.g. "176-602") to build [A176-602/0 lo-hi]. `extra` is appended verbatim
(Hydra overrides, incl. the +key=value form).
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, n=100, noise_ca=0.0, noise_frame=0.0, seed=None,
          contig=None, hotspots=None, extra=None) -> JobSpec:
    tgt = ctx.target or {}
    cfg = (ctx.containers or {}).get("rfdiffusion", {})
    script = cfg.get("script", "/app/RFdiffusion/scripts/run_inference.py")
    target_chain = tgt.get("target_chain", "A")
    binder_len = tgt.get("binder_len", [60, 120])

    contig = contig or tgt.get("contig")
    if not contig:
        tr = tgt.get("target_range")                       # e.g. "176-602"
        target_part = f"{target_chain}{tr}" if tr else f"{target_chain}1-999"
        contig = f"[{target_part}/0 {binder_len[0]}-{binder_len[1]}]"

    raw = hotspots if hotspots is not None else tgt.get("hotspots", [])
    hs = [h if str(h)[:1].isalpha() else f"{target_chain}{h}" for h in (raw or [])]

    cmd = ["python", script,
           f"inference.output_prefix={ctx.out_dir}/bb",
           f"inference.input_pdb={ctx.target_pdb}",
           f"contigmap.contigs={contig}",
           f"ppi.hotspot_res=[{','.join(hs)}]",
           f"inference.num_designs={n}",
           f"denoiser.noise_scale_ca={noise_ca}",
           f"denoiser.noise_scale_frame={noise_frame}"]
    if cfg.get("model_dir"):
        cmd.append(f"inference.model_directory_path={cfg['model_dir']}")
    elif cfg.get("ckpt"):
        cmd.append(f"inference.ckpt_override_path={cfg['ckpt']}")
    if cfg.get("schedule_dir"):
        cmd.append(f"+inference.schedule_directory_path={cfg['schedule_dir']}")
    if seed is not None:
        cmd.append(f"+inference.seed={seed}")
    cmd += list(extra or [])
    return JobSpec(image="rfdiffusion", command=cmd, outputs=["bb_*.pdb"],
                   gpus=1, mem_gb=32, timeout_min=180, name="rfdiffusion")
