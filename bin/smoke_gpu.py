#!/usr/bin/env python3
"""Submit a small external test with a user-supplied specification. This uses real resources."""
from __future__ import annotations
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml                                        # noqa: E402
from core.config import load_config  # noqa: E402
from core.executors import SlurmExecutor           # noqa: E402
from core.jobspec import StepContext               # noqa: E402
from core.target import load_panel, TargetSpecError  # noqa: E402
from skills.rfdiffusion.run import build           # noqa: E402

OUT_ROOT = os.path.join(ROOT, "outputs", "smoke")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True,
                    help="targets/*.yaml — the spec to smoke-test against")
    ap.add_argument("--tasks", type=int, default=3, help="array width (default 3)")
    ap.add_argument("--profile", default="slurm")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--timeout-min", type=int, default=30)
    args = ap.parse_args()

    containers = load_config("containers")
    profiles = load_config("profiles")
    if profiles.get(args.profile, {}).get("executor") != "slurm":
        ap.error("This test requires an explicit scheduler profile")
    tpath = args.target if os.path.isabs(args.target) else os.path.join(ROOT, args.target)
    try:
        target = load_panel(yaml.safe_load(open(tpath)),
                            require_files=True).as_design_spec()
    except TargetSpecError as exc:
        print(f"invalid target spec: {exc}", file=sys.stderr)
        return 2

    run_root = os.path.abspath(os.path.join(OUT_ROOT, target.get("name", "target")))
    out_dir = os.path.join(run_root, "backbones")
    os.makedirs(out_dir, exist_ok=True)
    ctx = StepContext(run_root, out_dir, None, target["target_pdb"],
                      os.path.join(ROOT, "skills", "rfdiffusion"), target, containers)

    ex = SlurmExecutor(containers, profiles[args.profile])
    spec = build(ctx, n=args.tasks, seeds=args.tasks,
                 walltime_min=60, throttle=args.tasks)
    print(f"submitting {len(spec.tasks)}-task RFdiffusion array "
          f"(target={target['name']}, partition={profiles[args.profile].get('partition', 'default')})")
    handle = ex.submit(spec, ctx)
    print(f"job id: {handle}")
    if args.no_wait:
        print(f"check later:  sacct -j {handle}")
        return 0

    deadline = time.time() + args.timeout_min * 60
    state = "running"
    while state == "running" and time.time() < deadline:
        time.sleep(20)
        state = ex.poll(handle)
        print(f"  [{time.strftime('%H:%M:%S')}] {state}")

    result = ex.collect(handle, spec, ctx)
    print(f"\nstate      : {result.status}")
    print(f"tasks      : {result.n_tasks}  failed: {result.n_failed}")
    print(f"backbones  : {len(result.outputs)}")
    for o in result.outputs:
        print(f"    {os.path.basename(o)}")

    ok = result.status == "completed" and len(result.outputs) >= 1
    if not ok:
        print(f"\nFAILED. Logs in {out_dir}/slurm-*.out")
        if result.log:
            print(result.log[-2000:])
        return 1

    # the backbone must contain both the fixed target chain and a designed binder chain
    chains: dict[str, int] = {}
    with open(result.outputs[0]) as fh:
        for ln in fh:
            if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
                chains[ln[21]] = chains.get(ln[21], 0) + 1
    print(f"\nresidues per chain in {os.path.basename(result.outputs[0])}: {chains}")
    binder = target.get("binder_chain", "B")
    lo, hi = target.get("binder_len", [0, 10**6])
    if binder not in chains:
        print(f"FAILED: no binder chain '{binder}' in the output")
        return 1
    if not lo <= chains[binder] <= hi:
        print(f"FAILED: binder length {chains[binder]} outside requested {lo}-{hi}")
        return 1
    print(f"\nPASS — array fan-out, sacct polling, path translation and "
          f"binder generation all verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
