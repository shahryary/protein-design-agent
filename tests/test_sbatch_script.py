#!/usr/bin/env python3
"""Guards on the generated sbatch script.

These exist because of a real bug: `set -euo pipefail` was emitted before the
`#SBATCH --array=` directive. sbatch stops parsing directives at the first command,
so the array directive was silently dropped and a 3-task array submitted as one
job. Nothing errored — it just produced a third of the designs. Any change to
_write_script must keep these invariants.
"""
from __future__ import annotations
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.executors import SlurmExecutor          # noqa: E402
from core.jobspec import JobSpec, StepContext     # noqa: E402

CONTAINERS = {"dummy": {"sif": __file__, "binds": ["/tmp:/tmpmnt"]}}  # sif must exist


def _ctx(tmp: str) -> StepContext:
    out = os.path.join(tmp, "step")
    os.makedirs(out, exist_ok=True)
    return StepContext(tmp, out, None, None, None, {}, CONTAINERS)


def _lines(path: str) -> list[str]:
    with open(path) as fh:
        return fh.read().splitlines()


def _check_directives_precede_commands(lines: list[str]) -> None:
    """No #SBATCH may appear after the first real command line."""
    seen_command = False
    for ln in lines:
        stripped = ln.strip()
        if not stripped or stripped.startswith("#!"):
            continue
        if stripped.startswith("#SBATCH"):
            assert not seen_command, (
                f"#SBATCH directive appears after a command — sbatch will IGNORE it:\n"
                f"  {ln}")
            continue
        if stripped.startswith("#"):
            continue
        seen_command = True


def test_array_script() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ex = SlurmExecutor(CONTAINERS, {"partition": "gpu"})
        ctx = _ctx(tmp)
        spec = JobSpec(image="dummy", tasks=[["echo", "a"], ["echo", "b"], ["echo", "c"]],
                       name="arr", throttle=2, gpus=1)
        lines = _lines(ex._write_script(spec, ctx))
        _check_directives_precede_commands(lines)
        joined = "\n".join(lines)
        assert "#SBATCH --array=0-2%2" in joined, "array directive missing/incorrect"
        assert "#SBATCH -J arr" in joined
        assert "slurm-%A_%a.out" in joined, "array log pattern must use %A_%a"
        assert "#SBATCH --gres=gpu:1" in joined
        # must cd into the step dir: RFdiffusion's Hydra writes outputs/ relative to CWD,
        # which otherwise lands in the source tree (seen 2026-09-18).
        assert f"cd {ctx.out_dir}" in joined, "script must cd into the step out_dir"
        # the task file must carry exactly one line per task
        with open(os.path.join(ctx.out_dir, "_tasks.txt")) as fh:
            assert len([l for l in fh if l.strip()]) == 3
        print("OK  array script: directives ordered, --array present, 3 task lines")


def test_single_script() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ex = SlurmExecutor(CONTAINERS, {"partition": "gpu"})
        ctx = _ctx(tmp)
        spec = JobSpec(image="dummy", command=["echo", "hello"], name="one", gpus=0)
        lines = _lines(ex._write_script(spec, ctx))
        _check_directives_precede_commands(lines)
        joined = "\n".join(lines)
        assert "--array" not in joined, "single job must not carry an array directive"
        assert "slurm-%j.out" in joined
        assert "--gres" not in joined, "gpus=0 must not request a GPU"
        assert "--nv" not in joined, "gpus=0 must not pass --nv"
        print("OK  single script: no array, no GPU request when gpus=0")


def test_gpu_type_pinning() -> None:
    """Check that the configured resource type reaches the generated script."""
    with tempfile.TemporaryDirectory() as tmp:
        ctx = _ctx(tmp)
        ex = SlurmExecutor(CONTAINERS, {"partition": "gpu", "gpu_type": "gpu_new"})
        spec = JobSpec(image="dummy", command=["true"], gpus=2, name="g")
        assert "#SBATCH --gres=gpu:gpu_new:2" in "\n".join(_lines(
            ex._write_script(spec, ctx)))

        # no gpu_type configured -> plain request, no type
        ex2 = SlurmExecutor(CONTAINERS, {"partition": "gpu"})
        joined = "\n".join(_lines(ex2._write_script(spec, _ctx(tmp))))
        assert "#SBATCH --gres=gpu:2" in joined and "gpu_new" not in joined

        # a JobSpec may override the profile
        ex3 = SlurmExecutor(CONTAINERS, {"partition": "gpu", "gpu_type": "gpu_new"})
        spec3 = JobSpec(image="dummy", command=["true"], gpus=1,
                        gpu_type="gpu_old", name="g3")
        assert "#SBATCH --gres=gpu:gpu_old:1" in "\n".join(_lines(
            ex3._write_script(spec3, _ctx(tmp))))
        print("OK  gpu_type: profile pins the type, spec can override, absent = untyped")


def test_gpu_exclude() -> None:
    """`gpu_exclude` must reach --exclude, and only for jobs that ask for a GPU."""
    with tempfile.TemporaryDirectory() as tmp:
        ex = SlurmExecutor(CONTAINERS, {"partition": "gpu", "gpu_type": None,
                                        "gpu_exclude": "node-old1,node-old2"})
        spec = JobSpec(image="dummy", command=["true"], gpus=1, name="x")
        lines = _lines(ex._write_script(spec, _ctx(tmp)))
        _check_directives_precede_commands(lines)          # must still be a DIRECTIVE
        assert "#SBATCH --exclude=node-old1,node-old2" in "\n".join(lines)

        # a CPU-only job must not carry a GPU-node exclusion: it would needlessly shrink
        # the pool for work that can run anywhere (e.g. an AlphaPulldown features job).
        cpu = JobSpec(image="dummy", command=["true"], gpus=0, name="c")
        assert "--exclude" not in "\n".join(_lines(ex._write_script(cpu, _ctx(tmp))))
        print("OK  gpu_exclude: emitted as a directive for GPU jobs, absent when gpus=0")


def test_walltime_formatting() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ex = SlurmExecutor(CONTAINERS, {})
        ctx = _ctx(tmp)
        spec = JobSpec(image="dummy", command=["true"], walltime_min=90, name="w")
        assert "#SBATCH -t 01:30:00" in "\n".join(_lines(ex._write_script(spec, ctx)))
        print("OK  walltime 90min -> 01:30:00")


if __name__ == "__main__":
    test_array_script()
    test_single_script()
    test_gpu_type_pinning()
    test_gpu_exclude()
    test_walltime_formatting()
    print("\nAll sbatch script guards passed.")
