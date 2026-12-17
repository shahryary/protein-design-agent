"""Run jobs locally, submit them to a scheduler, or simulate outputs for tests."""
from __future__ import annotations
import glob
import json
import os
import random
import shlex
import subprocess
import time
import uuid

from .jobspec import JobSpec, JobResult, StepContext

# sacct states that mean the job is over.
_TERMINAL_OK = {"COMPLETED"}
_TERMINAL_BAD = {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                 "BOOT_FAIL", "DEADLINE", "PREEMPTED", "REVOKED", "SPECIAL_EXIT"}


class Executor:
    """Protocol all executors implement."""

    def __init__(self, containers: dict, settings: dict | None = None):
        self.containers = containers
        self.settings = settings or {}
        self._jobs: dict[str, dict] = {}     # handle -> bookkeeping

    # ---- contract ---------------------------------------------------------
    def submit(self, spec: JobSpec, ctx: StepContext) -> str:  # pragma: no cover
        raise NotImplementedError

    def poll(self, handle: str) -> str:                        # pragma: no cover
        raise NotImplementedError

    def collect(self, handle: str, spec: JobSpec, ctx: StepContext) -> JobResult:
        rec = self._jobs.get(handle, {})
        status = self.poll(handle)
        outs = self._collect(ctx.out_dir, spec.outputs)
        return JobResult(handle, status, ctx.out_dir, outs,
                         rec.get("returncode", 0), rec.get("log", ""),
                         n_tasks=len(spec.argv_list), n_failed=rec.get("n_failed", 0))

    def run(self, spec: JobSpec, ctx: StepContext) -> JobResult:
        handle = self.submit(spec, ctx)
        poll_s = self.settings.get("poll_s", 30)
        while self.poll(handle) == "running":
            time.sleep(poll_s)
        return self.collect(handle, spec, ctx)

    # ---- container plumbing ----------------------------------------------
    def _sif(self, image_key: str) -> str:
        entry = self.containers.get(image_key)
        if not entry or not entry.get("sif"):
            raise KeyError(f"No .sif configured for '{image_key}' in containers.yaml")
        sif = entry["sif"]
        if not os.path.exists(sif):
            raise FileNotFoundError(
                f"Container image for '{image_key}' not found at {sif} — "
                f"check containers.local.yaml (run `bin/doctor.py` to check them all).")
        return sif

    def _binds(self, image_key: str) -> list[str]:
        entry = self.containers.get(image_key) or {}
        return list(entry.get("binds", []))

    # Fixed in-container mountpoints. Deep host paths often can't be created as bind
    # targets inside an image, so we mount at simple paths and rewrite commands to match.
    WORK_MNT = "/work"      # <- run_dir (all artifacts)
    SKILL_MNT = "/skill"    # <- the active skill folder (bundled scripts)
    INPUT_MNT = "/inputs"   # <- the target PDB's directory

    def _target_dir(self, ctx) -> str | None:
        tp = ctx.target_pdb
        if not tp or not os.path.isabs(tp) or not os.path.exists(tp):
            return None                                  # in-container path the user binds
        tdir = os.path.dirname(os.path.abspath(tp))
        if tdir.startswith(os.path.abspath(ctx.run_dir)):
            return None                                  # already covered by /work
        return tdir

    def _mounts(self, ctx) -> list[tuple[str, str]]:
        pairs = [(os.path.abspath(ctx.run_dir), self.WORK_MNT)]
        if ctx.skill_dir:
            pairs.append((os.path.abspath(ctx.skill_dir), self.SKILL_MNT))
        td = self._target_dir(ctx)
        if td:
            pairs.append((td, self.INPUT_MNT))
        return pairs

    def _translate(self, token: str, ctx) -> str:
        td = self._target_dir(ctx)
        if td:
            token = token.replace(td, self.INPUT_MNT)
        if ctx.skill_dir:
            token = token.replace(os.path.abspath(ctx.skill_dir), self.SKILL_MNT)
            token = token.replace(ctx.skill_dir, self.SKILL_MNT)
        token = token.replace(os.path.abspath(ctx.run_dir), self.WORK_MNT)
        token = token.replace(ctx.run_dir, self.WORK_MNT)
        return token

    def _materialize(self, argv: list[str], ctx, tag: str = "") -> list[str]:
        """In-container argv to hand apptainer.

        A multi-command shell step (`bash -c "<a> ; <b>"`) is written to a script file
        and invoked as `bash /work/<sid>/_step.sh`. Passing a long ';'-separated string
        as a bare `bash -c` argument lets everything after the first ';' escape into the
        OUTER shell, i.e. run outside the container. A script file has no such hazard.
        """
        cmd = [self._translate(t, ctx) for t in argv]
        if len(cmd) >= 3 and cmd[0] == "bash" and cmd[1] in ("-c", "-lc"):
            host_sh = os.path.join(ctx.out_dir, f"_step{tag}.sh")
            with open(host_sh, "w") as fh:
                fh.write("#!/bin/bash\nset -euo pipefail\n"
                         + cmd[2].replace(" ; ", "\n") + "\n")
            os.chmod(host_sh, 0o755)
            return ["bash", self._translate(host_sh, ctx)]
        return cmd

    def _apptainer_argv(self, spec: JobSpec, ctx, argv: list[str], tag: str = "") -> list[str]:
        sif = self._sif(spec.image)
        binds: list[str] = []
        for h, c in self._mounts(ctx):
            binds += ["--bind", f"{h}:{c}"]
        for b in self._binds(spec.image):
            binds += ["--bind", b]
        nv = ["--nv"] if spec.gpus else []
        return ["apptainer", "exec", *nv, *binds, sif, *self._materialize(argv, ctx, tag)]

    @staticmethod
    def _collect(out_dir: str, patterns: list[str]) -> list[str]:
        found: list[str] = []
        for pat in patterns:
            found += sorted(glob.glob(os.path.join(out_dir, pat)))
        return found


class LocalExecutor(Executor):
    """Runs apptainer directly. Array tasks run sequentially."""

    def submit(self, spec: JobSpec, ctx: StepContext) -> str:
        os.makedirs(ctx.out_dir, exist_ok=True)
        handle = "local-" + uuid.uuid4().hex[:8]
        logs, rc_total, n_failed = [], 0, 0
        for i, argv in enumerate(spec.argv_list):
            cmd = self._apptainer_argv(spec, ctx, argv, tag=f"_{i}" if spec.is_array else "")
            env = {**os.environ, **spec.env}
            proc = subprocess.run(cmd, cwd=ctx.out_dir, capture_output=True, text=True,
                                  timeout=spec.timeout_min * 60, env=env)
            logs.append(f"--- task {i} rc={proc.returncode} ---\n{proc.stdout}{proc.stderr}")
            if proc.returncode != 0:
                rc_total, n_failed = proc.returncode, n_failed + 1
        log = "\n".join(logs)[-8000:]
        with open(os.path.join(ctx.out_dir, "_task.log"), "w") as fh:
            fh.write("\n".join(logs))
        self._jobs[handle] = {"state": "failed" if n_failed else "completed",
                              "returncode": rc_total, "log": log, "n_failed": n_failed}
        return handle

    def poll(self, handle: str) -> str:
        return self._jobs.get(handle, {}).get("state", "failed")


class SlurmExecutor(Executor):
    """Submits sbatch scripts; state is read from sacct.

    A JobSpec with `tasks` becomes a job array: each task's argv is one line of
    `_tasks.txt`, and the sbatch script selects its line by $SLURM_ARRAY_TASK_ID.
    """

    def submit(self, spec: JobSpec, ctx: StepContext) -> str:
        os.makedirs(ctx.out_dir, exist_ok=True)
        sbatch_path = self._write_script(spec, ctx)
        out = subprocess.run(["sbatch", "--parsable", sbatch_path],
                             capture_output=True, text=True)
        if out.returncode != 0:
            handle = "nosub-" + uuid.uuid4().hex[:8]
            self._jobs[handle] = {"state": "failed", "returncode": out.returncode,
                                  "log": out.stderr, "n_failed": len(spec.argv_list)}
            return handle
        job_id = out.stdout.strip().split(";")[0]
        self._jobs[job_id] = {"state": "running", "returncode": 0, "log": "",
                              "n_failed": 0, "out_dir": ctx.out_dir,
                              "n_tasks": len(spec.argv_list)}
        with open(os.path.join(ctx.out_dir, "_slurm_job_id"), "w") as fh:
            fh.write(job_id + "\n")
        return job_id

    def _write_script(self, spec: JobSpec, ctx: StepContext) -> str:
        """Build the sbatch script.

        CRITICAL: sbatch stops reading `#SBATCH` directives at the first line that is
        not the shebang, a comment, or blank. Every directive must therefore be emitted
        BEFORE any command (including `set -euo pipefail`). Getting this wrong does not
        raise — sbatch silently ignores the trailing directives, so an array job submits
        as a single job and `-o`/`-J` are dropped. tests/test_sbatch_script.py guards it.
        """
        argvs = spec.argv_list
        parts = ([f"{h}:{c}" for h, c in self._mounts(ctx)]
                 + self._binds(spec.image) + list(spec.extra_binds))
        bind = ",".join(parts)
        sif = self._sif(spec.image)
        nv = "--nv " if spec.gpus else ""
        exports = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in spec.env.items())

        # ---- every #SBATCH directive is collected first ----
        partition = spec.partition or self.settings.get("partition")
        directives = [f"-p {partition}"] if partition else []
        if spec.nodelist:
            directives.append(f"-w {spec.nodelist}")
        account = self.settings.get("account")
        if account:
            directives.append(f"-A {account}")
        if spec.gpus:
            gpu_type = spec.gpu_type or self.settings.get("gpu_type")
            directives.append(f"--gres=gpu:{gpu_type}:{spec.gpus}" if gpu_type
                              else f"--gres=gpu:{spec.gpus}")
            gpu_exclude = self.settings.get("gpu_exclude")
            if gpu_exclude:
                directives.append(f"--exclude={gpu_exclude}")
        directives += [f"-c {spec.cpus}", f"--mem={spec.mem_gb}G",
                       f"-t {_hhmmss(spec.walltime_min)}", f"-J {spec.name}"]

        if spec.is_array:
            # one in-container argv per line; each array task selects its own line
            task_file = os.path.join(ctx.out_dir, "_tasks.txt")
            with open(task_file, "w") as fh:
                for i, argv in enumerate(argvs):
                    inner = " ".join(shlex.quote(t)
                                     for t in self._materialize(argv, ctx, tag=f"_{i}"))
                    fh.write(inner + "\n")
            n = len(argvs)
            directives.append(f"--array=0-{n - 1}%{min(spec.throttle, n)}")
            directives.append(f"-o {ctx.out_dir}/slurm-%A_%a.out")
            body = (
                f'LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {task_file})\n'
                f'echo "[task $SLURM_ARRAY_TASK_ID] $LINE"\n'
                f'eval apptainer exec {nv}--bind {bind} {shlex.quote(sif)} "$LINE"\n'
            )
        else:
            directives.append(f"-o {ctx.out_dir}/slurm-%j.out")
            inner = " ".join(shlex.quote(t) for t in self._materialize(argvs[0], ctx))
            body = f"apptainer exec {nv}--bind {bind} {shlex.quote(sif)} {inner}\n"

        header = "".join(f"#SBATCH {d}\n" for d in directives)
        # Run IN the step directory. Tools that write relative to the CWD — notably
        # RFdiffusion, whose Hydra config dumps `outputs/<date>/<time>/` wherever it is
        # launched — would otherwise scatter logs into the submit directory (i.e. into
        # the source tree). Keeping CWD at out_dir puts that debris with the run it
        # belongs to. LocalExecutor already passes cwd=out_dir for the same reason.
        cd = f"cd {shlex.quote(os.path.abspath(ctx.out_dir))}\n"
        script = ("#!/bin/bash\n" + header + "set -euo pipefail\n" + cd
                  + exports + body)
        path = os.path.join(ctx.out_dir, "job.sbatch")
        with open(path, "w") as fh:
            fh.write(script)
        return path

    def poll(self, handle: str) -> str:
        rec = self._jobs.get(handle)
        if rec is None:
            return "failed"
        if rec["state"] != "running":
            return rec["state"]
        states = self._sacct_states(handle)
        if not states:
            # not yet in the accounting DB; still queued/starting
            return "running" if self._squeue_active(handle) else "running"
        if any(s not in _TERMINAL_OK and s not in _TERMINAL_BAD for s in states):
            return "running"
        bad = [s for s in states if s in _TERMINAL_BAD]
        rec["n_failed"] = len(bad)
        rec["state"] = "failed" if bad else "completed"
        rec["log"] = self._tail_logs(rec.get("out_dir", ""))
        if bad:
            rec["returncode"] = 1
        return rec["state"]

    @staticmethod
    def _sacct_states(job_id: str) -> list[str]:
        """Terminal-aware state list. Array jobs report one row per task."""
        r = subprocess.run(
            ["sacct", "-j", job_id, "-n", "-P", "-X", "-o", "JobID,State"],
            capture_output=True, text=True)
        if r.returncode != 0:
            return []
        states = []
        for line in r.stdout.strip().splitlines():
            if not line.strip():
                continue
            fields = line.split("|")
            if len(fields) < 2:
                continue
            # "CANCELLED by 1234" -> "CANCELLED"
            states.append(fields[1].split()[0].strip())
        return states

    @staticmethod
    def _squeue_active(job_id: str) -> bool:
        r = subprocess.run(["squeue", "-h", "-j", job_id],
                           capture_output=True, text=True)
        return bool(r.stdout.strip())

    @staticmethod
    def _tail_logs(out_dir: str, n_files: int = 3, n_chars: int = 4000) -> str:
        if not out_dir:
            return ""
        logs = sorted(glob.glob(os.path.join(out_dir, "slurm-*.out")))[-n_files:]
        chunks = []
        for p in logs:
            try:
                with open(p, errors="replace") as fh:
                    chunks.append(f"--- {os.path.basename(p)} ---\n{fh.read()[-n_chars:]}")
            except OSError:
                pass
        return "\n".join(chunks)


class MockExecutor(Executor):
    """No compute. Fabricates outputs so the DAG can be tested without a GPU."""

    def __init__(self, containers=None, settings=None, n_designs: int = 12, seed: int = 0):
        super().__init__(containers or {}, settings)
        self.n = n_designs
        self.rng = random.Random(seed)

    def submit(self, spec: JobSpec, ctx: StepContext) -> str:
        os.makedirs(ctx.out_dir, exist_ok=True)
        # Panel fan-out: a task carrying `--member <id>` writes into its own subdir, the
        # same layout the real skills produce, so the panel gate is exercised for real.
        members = self._members(spec)
        targets = ([(os.path.join(ctx.out_dir, mid), mid, role)
                    for mid, role in members] if members
                   else [(ctx.out_dir, None, None)])
        for out_dir, mid, role in targets:
            os.makedirs(out_dir, exist_ok=True)
            for pat in spec.outputs:
                if "/" in pat:                     # per-member glob; handled by the loop
                    continue
                if pat.endswith(".json"):
                    self._fake_metrics(os.path.join(out_dir, pat), mid, role)
                elif pat.endswith(".tsv"):
                    self._fake_pymol_tsv(os.path.join(out_dir, pat), mid, role)
                elif "*" not in pat:
                    # A literal filename (e.g. keep_pilot.txt) must be created under THAT
                    # name, not renamed to design_NNN.txt. Otherwise a downstream step that
                    # reads it by name sees nothing. That gap let the mock pipeline pass
                    # while proteinmpnn silently designed zero sequences (2026-09-30):
                    # the test was green because the step emitted `true`.
                    path = os.path.join(out_dir, pat)
                    if os.path.basename(pat) == "keep_pilot.txt":
                        # survivor list, as the real pilot_filter writes it: container paths
                        with open(path, "w") as fh:
                            for i in range(self.n):
                                fh.write(f"/work/backbones/design_{i:03d}.pdb\n")
                    else:
                        open(path, "w").close()
                else:
                    ext = pat.split(".")[-1]
                    for i in range(self.n):
                        open(os.path.join(out_dir, f"design_{i:03d}.{ext}"), "w").close()
        handle = "mock-" + uuid.uuid4().hex[:8]
        self._jobs[handle] = {"state": "completed", "returncode": 0,
                              "log": "MOCK", "n_failed": 0}
        return handle

    @staticmethod
    def _members(spec: JobSpec) -> list[tuple[str, str]]:
        """(member_id, role) per array task, read back off the built commands."""
        found = []
        for argv in spec.argv_list:
            blob = " ".join(str(t) for t in argv)
            if "--member " not in blob:
                continue
            mid = blob.split("--member ")[1].split()[0]
            role = (blob.split("--role ")[1].split()[0]
                    if "--role " in blob else "positive")
            found.append((mid, role))
        return found

    def poll(self, handle: str) -> str:
        return self._jobs.get(handle, {}).get("state", "failed")

    def _fake_pymol_tsv(self, path: str, member=None, role=None) -> None:
        cols = ["pdb", "binder_len", "specificity_pct", "bsa", "hbonds",
                "clashes", "iface_plddt", "hotspots_hit", "keep", "error"]
        if member:
            cols = ["member", "role"] + cols
        r = self.rng
        # A negative member should mostly NOT be bound, or the counter-screen would
        # reject everything and the mock would look broken rather than realistic.
        lo_spec, hi_spec = (5, 45) if role == "negative" else (70, 98)
        lo_bsa, hi_bsa = (80, 450) if role == "negative" else (500, 1100)
        with open(path, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for i in range(self.n):
                row = [f"design_{i:03d}.pdb", r.randint(55, 110),
                       round(r.uniform(lo_spec, hi_spec), 1),
                       round(r.uniform(lo_bsa, hi_bsa), 1),
                       r.randint(1, 8), r.randint(0, 10),
                       round(r.uniform(70, 92), 1), r.randint(0, 5), 1, ""]
                if member:
                    row = [member, role or "positive"] + row
                fh.write("\t".join(str(x) for x in row) + "\n")

    def _fake_metrics(self, path: str, member=None, role=None) -> None:
        r = self.rng
        recs = [{
            **({"member": member, "role": role or "positive"} if member else {}),
            "design": f"design_{i:03d}",
            "plddt_monomer": round(r.uniform(70, 98), 1),
            "plddt_complex": round(r.uniform(70, 95), 1),
            "ipsae": round(r.uniform(0.45, 0.95), 3),
            "pdockq2": round(r.uniform(0.05, 0.5), 3),
            "lis": round(r.uniform(0.2, 0.6), 3),
            "rmsd": round(r.uniform(0.4, 1.8), 2),
            "clashes": r.choice([0, 0, 0, 0, 1, 3]),
            "quality_score": round(r.uniform(10, 60), 1),
            "hotspot_contacts": r.randint(0, 5),
            "radius_gyration": round(r.uniform(10, 18), 1),
            "specificity_pct": round(r.uniform(5, 45) if role == "negative"
                                     else r.uniform(60, 99), 1),
            "bsa": round(r.uniform(80, 450) if role == "negative"
                         else r.uniform(400, 1100), 1),
            "hbonds": r.randint(0, 8),
            "iface_plddt": round(r.uniform(65, 92), 1),
            "hotspots_hit": r.randint(0, 5),
        } for i in range(self.n)]
        with open(path, "w") as fh:
            json.dump(recs, fh, indent=2)


def _hhmmss(minutes: int) -> str:
    h, m = divmod(int(minutes), 60)
    return f"{h:02d}:{m:02d}:00"


EXECUTORS = {"local": LocalExecutor, "slurm": SlurmExecutor, "mock": MockExecutor}
