"""RFdiffusion binder backbone generation -> JobSpec.

Hotspots, binder length and target chain come from the shared target spec (ctx.target);
explicit args override. Spec hotspots are bare residue numbers (e.g. 496) and are
chain-prefixed here for RFdiffusion's ppi.hotspot_res (e.g. A496).
"""
from __future__ import annotations
from core.jobspec import JobSpec, StepContext


def build(ctx: StepContext, hotspots=None, binder_len=None, n=100,
          target_chain=None, ckpt="/opt/models/Complex_beta_ckpt.pt") -> JobSpec:
    tgt = ctx.target or {}
    target_chain = target_chain or tgt.get("target_chain", "A")
    binder_len = binder_len or tgt.get("binder_len", [60, 120])
    raw = hotspots if hotspots is not None else tgt.get("hotspots", [])
    hs = [h if str(h)[:1].isalpha() else f"{target_chain}{h}" for h in (raw or [])]
    contigs = f"[{target_chain}1-999/0 {binder_len[0]}-{binder_len[1]}]"
    command = [
        "python", "/app/RFdiffusion/scripts/run_inference.py",
        f"inference.output_prefix={ctx.out_dir}/bb",
        f"inference.input_pdb={ctx.target_pdb}",
        f"contigmap.contigs={contigs}",
        f"ppi.hotspot_res=[{','.join(hs)}]",
        f"inference.num_designs={n}",
        "denoiser.noise_scale_ca=0", "denoiser.noise_scale_frame=0",
        f"inference.ckpt_override_path={ckpt}",
    ]
    return JobSpec(image="rfdiffusion", command=command, outputs=["bb_*.pdb"],
                   gpus=1, mem_gb=32, timeout_min=180, name="rfdiffusion")
