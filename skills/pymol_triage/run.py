"""PyMOL interface triage on predicted complexes -> JobSpec.

Chains/region/hotspots come from the shared target spec (unified with pilot_filter).
With a target panel, this fans out into one task per member, each reading that member's
predictions and tagging its rows with `member`/`role` — the panel gate needs both to
tell a design that binds the intended ortholog from one that binds the counter-target.

This is the skill that measures epitope specificity, so it is the one that MUST follow
the panel: a counter-screen that only ever looks at the design target is not a
counter-screen.
"""
from __future__ import annotations
import math
import os
from core.jobspec import JobSpec, StepContext


def epitope_patch(pdb, chain, hotspots, region=None, radius=10.0):
    """Target residues within `radius` of the hotspot centroid — the patch specificity is
    measured against.

    Using the hotspots ALONE as the patch is too strict: measured 2026-09-30 over 529 real
    complexes, a 4-residue hotspot patch gave median specificity 0.0 and only 21 designs above
    30%, while this 10 A patch (13 residues) gave median 18.2 and 118. Crucially it SATURATES
    — widening to 12 A (21 residues) changed >=50% and >=70% not at all (26 and 7 either way),
    so 10 A is a natural boundary for the epitope neighbourhood rather than a tuned knob.

    Returns [] when it cannot be computed, and the caller then falls back to the hotspots;
    it never invents a patch, because a wrong patch yields a confident, meaningless number.
    """
    if not (pdb and hotspots and os.path.exists(pdb)):
        return []
    lo = hi = None
    if region:
        try:
            lo, hi = (int(x) for x in str(region).split("-")[:2])
        except ValueError:
            lo = hi = None
    ca = {}
    try:
        for l in open(pdb):
            if l.startswith("ATOM") and l[12:16].strip() == "CA" and l[21] == chain:
                r = int(l[22:26])
                if lo is not None and not (lo <= r <= hi):
                    continue
                ca[r] = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
    except (OSError, ValueError):
        return []
    hs = [ca[h] for h in hotspots if h in ca]
    if not hs:
        return []
    cen = [sum(c[i] for c in hs) / len(hs) for i in range(3)]
    return sorted(r for r, c in ca.items() if math.dist(c, cen) <= radius)


def build(ctx: StepContext, throttle=8, epitope_radius=10.0) -> JobSpec:
    tgt = ctx.target or {}
    bchain = tgt.get("binder_chain", "B")
    panel = tgt.get("panel")
    script = f"{ctx.skill_dir}/triage_interface_pymol.py"

    members = panel or [{"id": "primary", "role": "positive",
                         "chain": tgt.get("target_chain", "A"),
                         "region": tgt.get("region"),
                         "hotspots": tgt.get("hotspots") or []}]
    fanned = bool(panel) and len(members) > 1

    tasks = []
    for m in members:
        # per-member overrides fall back to the spec-level values
        region = m.get("region") or tgt.get("region")
        if not region:
            raise ValueError(
                f"pymol_triage: panel member '{m['id']}' has no `region`, and the target "
                f"spec has none either. Specificity scoring needs the epitope span — "
                f"there is deliberately no default, because inheriting another target's "
                f"region yields confident nonsense.")
        hs_list = list(m.get("hotspots") or tgt.get("hotspots") or [])
        hotspots = ",".join(str(h) for h in hs_list)
        tchain = m.get("chain", tgt.get("target_chain", "A"))
        # Epitope patch for specificity scoring, computed per member from ITS own target PDB
        # so each ortholog gets the patch in its own numbering. Falls back to the hotspots.
        patch = epitope_patch(m.get("pdb") or tgt.get("target_pdb"), tchain, hs_list,
                              region=region, radius=epitope_radius)
        epi = f" --epitope {','.join(str(r) for r in patch)}" if patch else ""
        indir = f"{ctx.prev_dir}/{m['id']}" if fanned else ctx.prev_dir
        odir = f"{ctx.out_dir}/{m['id']}" if fanned else ctx.out_dir
        tsv = f"{odir}/stage1_interface_report.tsv"
        tag = (f" --member {m['id']} --role {m.get('role', 'positive')}"
               if panel else "")
        tasks.append(["bash", "-c",
                      (f"mkdir -p {odir} && cd {odir} && pymol -cq {script} -- "
                       f"{indir} {tsv} --target-chain {tchain} --binder-chain {bchain} "
                       f"--region {region} --hotspots {hotspots}{epi}{tag}")])

    outputs = ["stage1_interface_report.tsv", "keep_stage1_all.txt"]
    if fanned:
        outputs += ["*/stage1_interface_report.tsv"]
    # 180 min, not 60. Each complex now costs three SASA passes (the BSA fix creates the two
    # chains as separate objects, because measuring them in-complex gave ~0 by construction)
    # plus a 13-residue epitope selection, over ~1800 complexes per member rather than the
    # few hundred this was first sized for. A timeout here is expensive in the usual way:
    # no manifest, and the blocking driver dies with it.
    return JobSpec(image="pymol", tasks=tasks, outputs=outputs, gpus=0, mem_gb=8,
                   cpus=2, walltime_min=180, timeout_min=180, throttle=throttle,
                   name="pymol_triage")
