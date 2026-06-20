"""Pipeline runner.

Loads a pipeline YAML, topologically orders the steps by their `after` edges,
and runs each one. Container steps go through the Executor; `analysis` steps run
in-process (filter / rank / report). Every step writes a provenance manifest so a
run is reproducible — the whole point for a published scientific tool.
"""
from __future__ import annotations
import json
import os
import time
import uuid

import yaml

from .jobspec import StepContext
from .skills import load_build, SKILLS_DIR
from skills.analysis import metrics as A


def _toposort(steps: list[dict]) -> list[dict]:
    by_id = {s["id"]: s for s in steps}
    done, order = set(), []

    def visit(sid, stack):
        if sid in done:
            return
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
    and run-level flags such as `find_hotspots`. On error it fails open (runs the step).
    """
    expr = step.get("when")
    if not expr:
        return True
    try:
        return bool(eval(expr, {"__builtins__": {}}, {"target": target or {}, **flags}))
    except Exception:
        return True


def run_pipeline(pipeline_path: str, executor, target: dict | None = None,
                 run_id: str | None = None, runs_dir: str = "runs",
                 find_hotspots: bool = False) -> dict:
    spec = yaml.safe_load(open(pipeline_path))
    steps = _toposort(spec["steps"])
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    run_dir = os.path.abspath(os.path.join(runs_dir, run_id))
    os.makedirs(run_dir, exist_ok=True)
    workdirs: dict[str, str | None] = {}
    skipped: list[str] = []
    target = dict(target or {})                      # mutable: steps may enrich it (e.g. hotspots)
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
    prev = _afters(step)
    if "filter" in step:                                  # gate node
        recs = A.load_metrics(workdirs[prev[0]])
        kept = A.apply_filter(recs, step["filter"])
        A.write_metrics(ctx.out_dir, kept)
    elif "rank_by" in step:                               # report node
        merged = A.merge_consensus(*[A.load_metrics(workdirs[p]) for p in prev])
        ranked = A.rank(merged, step["rank_by"])
        A.write_report(ctx.out_dir, ranked)
    else:
        raise ValueError(f"analysis step '{step['id']}' needs 'filter' or 'rank_by'")


def _write_manifest(out_dir, sid, skill, args, prev) -> None:
    manifest = {"step": sid, "skill": skill, "args": args, "after": prev,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(out_dir, "_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
