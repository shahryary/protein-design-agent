#!/usr/bin/env python3
"""Validate and explain a target spec before spending GPU on it.

A malformed panel does not crash — it quietly designs against the wrong structure, or
counter-screens against nothing. Both produce a plausible-looking run. Check first:

    python3 bin/panel.py --target targets/example_panel_crossreactive.yaml
    python3 bin/panel.py --target targets/<your_target>.yaml --check-files
"""
from __future__ import annotations
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml                                              # noqa: E402
from core.target import load_panel, TargetSpecError      # noqa: E402

GREEN, RED, YELLOW, DIM, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--check-files", action="store_true",
                    help="also require every panel PDB to exist on disk")
    args = ap.parse_args()

    path = args.target if os.path.isabs(args.target) else os.path.join(ROOT, args.target)
    spec = yaml.safe_load(open(path))
    try:
        panel = load_panel(spec, require_files=args.check_files)
    except TargetSpecError as exc:
        print(f"{RED}INVALID{RESET} {os.path.basename(path)}\n  {exc}")
        return 1

    print(f"{GREEN}VALID{RESET}  {panel.name}   {DIM}({os.path.basename(path)}){RESET}\n")
    print(f"  design_against : {panel.design_against}"
          f"   {DIM}<- generation is conditioned on this structure ONLY{RESET}")
    print(f"  binder         : chain {spec.get('binder_chain', 'B')}, "
          f"length {spec.get('binder_len', '?')}")
    if panel.conditions:
        print(f"  conditions     : {panel.conditions}"
              f"   {YELLOW}(not modelled by any predictor in this stack){RESET}")

    print(f"\n  {'member':<16}{'role':<10}{'chain':<7}{'region':<14}{'hotspots':<18}pdb")
    for m in panel.members:
        mark = "*" if m.id == panel.design_against else " "
        exists = "" if os.path.exists(m.pdb) else f" {RED}(missing){RESET}"
        hs = ",".join(str(h) for h in m.hotspots) or "-"
        print(f" {mark}{m.id:<16}{m.role:<10}{m.chain:<7}{str(m.region or '-'):<14}"
              f"{hs:<18}{DIM}{m.pdb}{RESET}{exists}")

    n_pos, n_neg = len(panel.positives), len(panel.negatives)
    print(f"\n  {n_pos} positive(s), {n_neg} negative(s)")
    print(f"  per design this costs {len(panel.members)} complex prediction(s) "
          f"+ {len(panel.members)} triage run(s)")

    if not n_neg:
        print(f"  {YELLOW}NOTE{RESET} No negative members to check.")
    if panel.is_single:
        print(f"  {DIM}single-target spec (legacy shape) — valid, runs unchanged{RESET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
