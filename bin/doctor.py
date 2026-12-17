#!/usr/bin/env python3
"""Check local prerequisites for external execution. Use --quick to skip container probes."""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.config import load_config  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GREEN, RED, YELLOW, DIM, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"

# In-container paths to probe, per container key. (config field, required?)
PROBE_FIELDS = {
    "rfdiffusion": [("script", True), ("model_dir", True), ("ckpt", False)],
    "proteinmpnn": [("script_vanilla", True), ("script_dlbd", False)],
    "colabfold": [("binary", True), ("script_af2ig", False)],
    "boltz2": [("binary", True)],
    "opendde": [("data_root", True)],
    # All optional: AlphaPulldown is a nice-to-have MSA/template route, not on the
    # critical path, so a missing image or a moved site-packages path must WARN and
    # never FAIL preflight. (objects_patch is repo-relative, so it is checked
    # separately below, not probed inside the container.)
    "alphapulldown": [("features_binary", False), ("predict_binary", False),
                      ("objects_target", False), ("data_dir", False)],
    "boltzgen": [("design_ckpt", True), ("ifold_ckpt", True),
                 ("folding_ckpt", True), ("moldir", True)],
}


class Report:
    def __init__(self) -> None:
        self.fails: list[str] = []
        self.warns: list[str] = []

    def ok(self, msg: str, extra: str = "") -> None:
        print(f"  {GREEN}PASS{RESET}  {msg}" + (f" {DIM}{extra}{RESET}" if extra else ""))

    def fail(self, msg: str, extra: str = "") -> None:
        print(f"  {RED}FAIL{RESET}  {msg}" + (f" {DIM}{extra}{RESET}" if extra else ""))
        self.fails.append(msg)

    def warn(self, msg: str, extra: str = "") -> None:
        print(f"  {YELLOW}WARN{RESET}  {msg}" + (f" {DIM}{extra}{RESET}" if extra else ""))
        self.warns.append(msg)

    def note(self, msg: str, extra: str = "") -> None:
        """Informational only: counts toward neither failures nor warnings.

        For capability that is present but optional -- e.g. a group-gated GPU partition.
        Reporting it as a WARN would imply something is wrong, and reporting it as a PASS
        would imply it is required; many users will not have access to it at all.
        """
        print(f"  {DIM}NOTE{RESET}  {msg}" + (f" {DIM}{extra}{RESET}" if extra else ""))


def section(title: str) -> None:
    print(f"\n{title}\n" + "-" * len(title))


def human(n: int) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024.0
    return f"{n:.0f}P"


def check_host_tools(rep: Report) -> None:
    section("Host tools")
    for tool, required in (("apptainer", True), ("sbatch", True),
                           ("squeue", True), ("sacct", True)):
        path = shutil.which(tool)
        if path:
            rep.ok(tool, path)
        elif required:
            rep.fail(f"{tool} not on PATH")
        else:
            rep.warn(f"{tool} not on PATH")

    section("Orchestrator Python")
    print(f"  {DIM}interpreter: {sys.executable} ({sys.version.split()[0]}){RESET}")
    for mod in ("yaml", "numpy", "pandas", "Bio", "scipy"):
        try:
            __import__(mod)
            rep.ok(f"python module {mod}")
        except ImportError:
            (rep.fail if mod == "yaml" else rep.warn)(f"python module {mod} missing")


def check_containers(cfg: dict, rep: Report, quick: bool) -> None:
    section("Container images (.sif)")
    for key, entry in cfg.items():
        sif = (entry or {}).get("sif")
        if not sif:
            rep.fail(f"{key}: no 'sif' configured")
            continue
        if os.path.exists(sif):
            rep.ok(f"{key}", f"{human(os.path.getsize(sif))}  {sif}")
        else:
            rep.fail(f"{key}: image missing", sif)

    section("Host bind mounts (model weights / databases)")
    seen = set()
    for key, entry in cfg.items():
        for bind in (entry or {}).get("binds", []):
            host = bind.split(":")[0]
            if host in seen:
                continue
            seen.add(host)
            if os.path.isdir(host):
                rep.ok(f"{host}", f"(for {key})")
            else:
                rep.fail(f"bind source missing: {host}", f"(for {key})")

    if quick:
        return

    section("In-container paths (probed with apptainer exec)")
    for key, fields in PROBE_FIELDS.items():
        entry = cfg.get(key) or {}
        sif = entry.get("sif")
        if not sif or not os.path.exists(sif):
            rep.warn(f"{key}: skipped, image unavailable")
            continue
        wanted = [(f, req) for f, req in fields if entry.get(f)]
        if not wanted:
            continue
        binds: list[str] = []
        for b in entry.get("binds", []):
            binds += ["--bind", b]
        # one apptainer spawn per image: probe every path in a single shell
        script = "; ".join(
            f'[ -e {entry[f]!r} ] && echo "OK {f}" || echo "MISS {f}"' for f, _ in wanted
        )
        try:
            proc = subprocess.run(["apptainer", "exec", *binds, sif, "bash", "-c", script],
                                  capture_output=True, text=True, timeout=600)
            results = dict(
                (ln.split()[1], ln.split()[0])
                for ln in proc.stdout.splitlines() if ln.startswith(("OK ", "MISS "))
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            rep.warn(f"{key}: probe failed ({type(exc).__name__})")
            continue
        for field, required in wanted:
            state = results.get(field)
            label = f"{key}.{field}"
            if state == "OK":
                rep.ok(label, entry[field])
            elif required:
                rep.fail(f"{label} not found in image", entry[field])
            else:
                rep.warn(f"{label} not found in image", entry[field])

    # Check an optional user-supplied patch separately.
    apd = cfg.get("alphapulldown") or {}
    patch_rel = apd.get("objects_patch")
    if patch_rel:
        patch_abs = patch_rel if os.path.isabs(patch_rel) else os.path.join(ROOT, patch_rel)
        if os.path.exists(patch_abs):
            rep.ok("alphapulldown.objects_patch (host)", patch_rel)
        else:
            rep.warn("alphapulldown.objects_patch missing — local-a3m route unavailable",
                     patch_rel)


def check_slurm(rep: Report) -> None:
    section("Configured scheduler partitions")
    profiles = load_config("profiles")
    wanted = {p["partition"] for p in profiles.values()
              if isinstance(p, dict) and p.get("partition")}
    if not wanted:
        rep.note("No explicit partitions configured")
        return
    if not shutil.which("sinfo"):
        rep.fail("sinfo unavailable")
        return
    out = subprocess.run(["sinfo", "-h", "-o", "%P"], capture_output=True, text=True)
    if out.returncode:
        rep.fail("Cannot query configured partitions")
        return
    available = {p.rstrip("*") for p in out.stdout.split()}
    for part in sorted(wanted):
        (rep.ok if part in available else rep.fail)(f"partition '{part}'")


def check_workspace(rep: Report) -> None:
    section("Workspace")
    outputs = os.path.join(ROOT, "outputs")
    for path in (outputs, os.path.join(outputs, "runs")):
        os.makedirs(path, exist_ok=True)
        if os.access(path, os.W_OK):
            rep.ok(f"writable: {path}")
        else:
            rep.fail(f"NOT writable: {path}")
    try:
        st = os.statvfs(outputs)
        free = st.f_bavail * st.f_frsize
        rep.note(f"Free space for outputs: {human(free)}")
    except OSError:
        rep.warn("could not stat free space")

    ipsae = os.path.join(ROOT, "skills", "ipsae", "IPSAE", "ipsae.py")
    (rep.ok if os.path.exists(ipsae) else rep.fail)(
        "bundled IPSAE/ipsae.py", ipsae)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="skip in-container probes (fast, no apptainer spawn)")
    args = ap.parse_args()

    cfg = load_config("containers")
    rep = Report()
    print(f"{DIM}doctor — preflight for the binder-design stack{RESET}")
    check_host_tools(rep)
    check_containers(cfg, rep, args.quick)
    check_slurm(rep)
    check_workspace(rep)

    section("Summary")
    if rep.fails:
        print(f"  {RED}{len(rep.fails)} FAIL{RESET}, {YELLOW}{len(rep.warns)} WARN{RESET}")
        for f in rep.fails:
            print(f"    {RED}x{RESET} {f}")
    else:
        print(f"  {GREEN}All required checks passed{RESET}"
              f" ({YELLOW}{len(rep.warns)} warning(s){RESET})")
    for w in rep.warns:
        print(f"    {YELLOW}!{RESET} {w}")
    return 1 if rep.fails else 0


if __name__ == "__main__":
    sys.exit(main())
