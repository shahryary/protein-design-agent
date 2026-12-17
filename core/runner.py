"""Run a trusted workflow in dependency order and record completed steps."""
from __future__ import annotations
import json
import os
import time
import uuid

import yaml

from .jobspec import StepContext
from .skills import load_build, SKILLS_DIR
from .target import load_panel, validate_id
from skills.analysis import metrics as A


def _toposort(steps: list[dict]) -> list[dict]:
    by_id = {}
    for step in steps:
        sid = step["id"]
        validate_id(sid, "step")
        validate_id(step["skill"], "skill")
        if sid in by_id:
            raise ValueError(f"duplicate step id: {sid}")
        by_id[sid] = step
    done, order = set(), []

    def visit(sid, stack):
        if sid in done:
            return
        if sid not in by_id:
            raise ValueError(f"unknown dependency: {sid}")
        if sid in stack:
            raise ValueError(f"cycle through step '{sid}'")
        stack.add(sid)
        for dep in _afters(by_id[sid]):
            visit(dep, stack)
        stack.discard(sid)
        done.add(sid)
        order.append(by_id[sid])

    for s in steps:
        visit(s["id"], set())
    return order


def _afters(step: dict) -> list[str]:
    a = step.get("after")
    return [] if a is None else ([a] if isinstance(a, str) else list(a))


def _should_run(step: dict, target: dict, flags: dict) -> bool:
    """A step runs unless its `when` expression evaluates falsey.

    `when` is trusted pipeline config (like analysis filters). It sees `target` (the spec)
    and run-level flags such as `find_hotspots`. Invalid conditions stop execution.
    """
    expr = step.get("when")
    if isinstance(expr, bool):
        return expr
    if expr is None:
        return True
    try:
        return bool(eval(expr, {"__builtins__": {}}, {"target": target or {}, **flags}))
    except Exception as exc:
        raise ValueError(f"Invalid condition for step {step['id']!r}") from exc


def run_pipeline(pipeline_path: str, executor, target: dict | None = None,
                 run_id: str | None = None, runs_dir: str = "runs",
                 find_hotspots: bool = False, resume: bool = False) -> dict:
    """Skip completed steps on resume, replaying any recorded target updates."""
    if resume and not run_id:
        raise ValueError("Resume requires an existing run ID")
    with open(pipeline_path) as fh:
        spec = yaml.safe_load(fh)
    steps = _toposort(spec["steps"])
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    validate_id(run_id, "run")
    run_dir = os.path.abspath(os.path.join(runs_dir, run_id))
    if resume and not os.path.isdir(run_dir):
        raise ValueError("Cannot resume a run that does not exist")
    panel = load_panel(target or {})
    os.makedirs(run_dir, exist_ok=resume)
    workdirs: dict[str, str | None] = {}
    skipped: list[str] = []
    # Normalise the target spec into a panel, then hand skills the projected view:
    # generation-side skills keep reading the flat legacy keys (target_pdb, hotspots, …)
    # taken from the design member, while evaluation-side skills read `panel`.
    print(f"  target: {panel.summary()}")
    target = panel.as_design_spec()                  # mutable: steps may enrich it
    flags = {"find_hotspots": find_hotspots}

    for step in steps:
        sid, skill = step["id"], step["skill"]
        prev = _afters(step)
        prev_dir = workdirs.get(prev[0]) if prev else None

        if not _should_run(step, target, flags):     # e.g. hotspots already provided
            workdirs[sid] = prev_dir                  # transparent pass-through for downstream
            skipped.append(sid)
            continue

        out_dir = os.path.join(run_dir, sid)
        os.makedirs(out_dir, exist_ok=True)

        if resume and os.path.exists(os.path.join(out_dir, "_manifest.json")):
            # Completed in an earlier attempt. Still apply any target enrichment it recorded
            # (e.g. hotspot_finder's residues), or downstream steps would silently lose it.
            upd_r = os.path.join(out_dir, "target_update.json")
            if os.path.exists(upd_r):
                data_r = json.load(open(upd_r))
                if isinstance(data_r, dict):
                    target.update(data_r)
            print(f"  [{sid}] resume: already complete, skipping")
            workdirs[sid] = out_dir
            skipped.append(sid)
            continue
        skill_dir = os.path.join(SKILLS_DIR, skill)
        ctx = StepContext(run_dir, out_dir, prev_dir, target.get("target_pdb"),
                          skill_dir, target, getattr(executor, "containers", {}))
        args = step.get("args", {}) or {}

        if skill == "analysis":
            _run_analysis(step, ctx, workdirs)
        else:
            job = load_build(skill)(ctx, **args)
            result = executor.run(job, ctx)
            if result.status != "completed":
                raise RuntimeError(f"step '{sid}' failed (rc={result.returncode})\n{result.log}")

        # a step (e.g. hotspot_finder) can enrich the shared target spec for downstream steps
        upd = os.path.join(out_dir, "target_update.json")
        if os.path.exists(upd):
            data = json.load(open(upd))
            if isinstance(data, dict):
                target.update(data)

        _write_manifest(out_dir, sid, skill, args, prev)
        workdirs[sid] = out_dir

    executed = [s for s in workdirs if s not in skipped]
    return {"run_id": run_id, "run_dir": run_dir, "steps": executed,
            "skipped": skipped, "target": target}


def _run_analysis(step: dict, ctx: StepContext, workdirs: dict) -> None:
    """Apply the configured filters and ranking rules or write a report."""
    prev = _afters(step)

    if "panel" in step:                                   # counter-screening gate
        cfg = step["panel"] or {}
        recs = A.load_metrics(workdirs[prev[0]])
        kept, verdicts = A.panel_gate(
            recs, cfg["binds"],
            require_positives=cfg.get("require_positives", "all"),
            forbid_negatives=cfg.get("forbid_negatives", True))
        A.write_verdicts(ctx.out_dir, verdicts)
        n_designs = len(verdicts)
        missed = sum(1 for v in verdicts if v["reason"] == "missed_positives")
        promiscuous = sum(1 for v in verdicts if v["reason"] == "bound_negatives")
        if "top_n" in step:
            kept = A.rank(kept, step.get("rank_by", ["ipsae"]))[: int(step["top_n"])]
        A.write_metrics(ctx.out_dir, kept)
        print(f"  [{step['id']}] panel: {n_designs} designs -> {len(kept)} kept "
              f"({missed} missed a positive, {promiscuous} bound a negative)")
        if not kept and n_designs:
            print(f"  [{step['id']}] WARNING: no design satisfied the panel. "
                  f"Check panel_verdicts.json — if most are 'bound_negatives' the "
                  f"epitope may not be selective; if 'missed_positives', it may not "
                  f"be conserved across the positives.")
        return

    is_gate = "filter" in step or "top_n" in step
    if is_gate:
        recs = A.load_metrics(workdirs[prev[0]])
        n_in = len(recs)
        if "filter" in step:
            recs = A.apply_filter(recs, step["filter"])
        n_filtered = len(recs)
        if "top_n" in step:
            recs = A.rank(recs, step.get("rank_by", ["ipsae"]))[: int(step["top_n"])]
        print(f"  [{step['id']}] {n_in} -> {n_filtered} after filter"
              f" -> {len(recs)} kept")
        A.write_metrics(ctx.out_dir, recs)
        if not recs and n_in:
            print(f"  [{step['id']}] WARNING: gate removed every design "
                  f"({n_in} in). Loosen the threshold or inspect upstream metrics.")
    elif "rank_by" in step:                               # report node
        merged = A.merge_consensus(*[A.load_metrics(workdirs[p]) for p in prev])
        ranked = A.rank(merged, step["rank_by"])
        A.write_report(ctx.out_dir, ranked)
        print(f"  [{step['id']}] report: {len(ranked)} designs ranked by "
              f"{', '.join(step['rank_by'])}")
    else:
        raise ValueError(
            f"analysis step '{step['id']}' needs 'filter', 'top_n', 'panel', or 'rank_by'")


def _write_manifest(out_dir, sid, skill, args, prev) -> None:
    manifest = {"step": sid, "skill": skill, "args": args, "after": prev,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(out_dir, "_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
