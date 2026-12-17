#!/usr/bin/env python3
"""Run a trusted workflow, using synthetic data by default.

Use --dry-run to preview step commands. Some steps require upstream files
and cannot be built in a preview.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml  # noqa: E402
from core.config import load_config  # noqa: E402
from core.executors import EXECUTORS  # noqa: E402
from core.runner import run_pipeline, _toposort, _should_run  # noqa: E402
from core.target import load_panel  # noqa: E402


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def dry_run(pipeline: str, target: dict, containers: dict, settings: dict,
            find_hotspots: bool = False) -> None:
    """Print what each container step would execute, without submitting."""
    from core.jobspec import StepContext
    from core.skills import load_build, SKILLS_DIR

    with open(pipeline) as fh:
        spec = yaml.safe_load(fh)
    run_dir = os.path.join(settings.get("runs_dir", "runs"), "DRYRUN")

    # Normalise exactly as run_pipeline does, or the skills see the raw panel mapping
    # instead of the projected design spec and every fan-out step fails here only.
    panel = load_panel(target)
    target = panel.as_design_spec()

    print(f"pipeline : {os.path.basename(pipeline)}")
    print(f"target   : {panel.summary()}")
    print(f"design   : {target.get('target_pdb')}")
    print(f"hotspots : {target.get('hotspots')}   binder_len: {target.get('binder_len')}")
    print("=" * 78)
    for step in _toposort(spec["steps"]):
        if not _should_run(step, target, {"find_hotspots": find_hotspots}):
            print(f"\n[{step['id']}] skipped by condition")
            continue
        sid, skill = step["id"], step["skill"]
        if skill == "analysis":
            if "panel" in step:
                cfg = step["panel"]
                rule = (f"panel counter-screen: binds={cfg['binds']!r} "
                        f"require_positives={cfg.get('require_positives', 'all')} "
                        f"forbid_negatives={cfg.get('forbid_negatives', True)}")
            else:
                rule = step.get("filter") or f"rank_by {step.get('rank_by')}"
            if "top_n" in step:
                rule += f"  [top_n={step['top_n']}]"
            print(f"\n[{sid}]  analysis  ->  {rule}")
            continue
        out_dir = os.path.join(run_dir, sid)
        ctx = StepContext(run_dir, out_dir, None, target.get("target_pdb"),
                          os.path.join(SKILLS_DIR, skill), target, containers)
        try:
            job = load_build(skill)(ctx, **(step.get("args") or {}))
        except Exception as exc:                       # a skill may need upstream files
            print(f"\n[{sid}]  {skill}  ->  (cannot build without upstream: {exc})")
            continue
        kind = f"array x{len(job.tasks)}" if job.is_array else "single"
        print(f"\n[{sid}]  {skill}  ({kind}, gpus={job.gpus}, "
              f"mem={job.mem_gb}G, t={job.walltime_min}min)")
        for argv in job.argv_list[:2]:
            print("    " + " ".join(str(t) for t in argv))
        if len(job.argv_list) > 2:
            print(f"    ... and {len(job.argv_list) - 2} more task(s)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="targets/*.yaml design spec")
    ap.add_argument("--pipeline", required=True, help="pipelines/*.yaml")
    ap.add_argument("--profile", default="mock",
                    help="profile key in config/profiles.yaml (default: mock)")
    ap.add_argument("--run-id", default=None, help="resume/name this run")
    ap.add_argument("--find-hotspots", action="store_true",
                    help="run hotspot_finder even if the spec already lists hotspots")
    ap.add_argument("--resume", action="store_true",
                    help="skip steps that already completed in this run-id (they carry a "
                         "_manifest.json). Use after fixing a late-step failure so the "
                         "expensive early steps are not recomputed.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands that would run; submit nothing")
    args = ap.parse_args()

    if args.resume and not args.run_id:
        ap.error("--resume requires --run-id")
    # Keep the demo independent of private settings and external executors.
    local = args.profile != "mock"
    containers = load_config("containers", local=local)
    profiles = load_config("profiles", local=local)
    if args.profile not in profiles:
        print(f"unknown profile '{args.profile}'. Available: {', '.join(profiles)}",
              file=sys.stderr)
        return 2
    settings = profiles[args.profile]
    with open(_abs(args.target)) as fh:
        target = yaml.safe_load(fh)
    pipeline = _abs(args.pipeline)

    if args.dry_run:
        dry_run(pipeline, target, containers, settings, args.find_hotspots)
        return 0

    if args.profile == "mock" and settings.get("executor") != "mock":
        ap.error("The mock profile must use the mock executor")
    executor_cls = EXECUTORS[settings["executor"]]
    executor = executor_cls(containers, settings)
    runs_dir = settings.get("runs_dir", os.path.join("outputs", "runs"))

    started = time.time()
    print(f"campaign: target={target.get('name')} pipeline={os.path.basename(pipeline)} "
          f"profile={args.profile}")
    info = run_pipeline(pipeline, executor, target=target, run_id=args.run_id,
                        runs_dir=runs_dir, find_hotspots=args.find_hotspots,
                        resume=args.resume)
    elapsed = (time.time() - started) / 60.0

    print(f"\nrun_id  : {info['run_id']}")
    print(f"run_dir : {info['run_dir']}")
    print(f"steps   : {', '.join(info['steps'])}")
    if info["skipped"]:
        print(f"skipped : {', '.join(info['skipped'])}")
    print(f"elapsed : {elapsed:.1f} min")

    summary = os.path.join(info["run_dir"], "campaign.json")
    with open(summary, "w") as fh:
        json.dump({**info, "elapsed_min": round(elapsed, 2),
                   "profile": args.profile,
                   "pipeline": os.path.basename(pipeline)}, fh, indent=2)
    print(f"summary : {summary}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, yaml.YAMLError) as exc:
        print(f"Campaign error: {exc}", file=sys.stderr)
        sys.exit(2)
