"""Executors: the only layer that knows where compute runs.

All three share one contract — `run(spec, ctx) -> JobResult` — so the runner is
backend-blind. Local and Slurm both shell out to `apptainer exec --nv`, matching
how the .sif images are already invoked. Mock runs nothing and fabricates plausible
outputs, which is what lets the whole pipeline be exercised in CI with no GPU.

NOTE: real production SLURM should split submit/poll/fetch so a multi-hour job
isn't held open by a blocking call. run() below block-polls for brevity; the
durable workflow engine is meant to own the polling. Marked TODO inline.
"""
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


class Executor:
    """Protocol all executors implement."""
    def __init__(self, containers: dict, settings: dict | None = None):
        self.containers = containers
        self.settings = settings or {}

    def run(self, spec: JobSpec, ctx: StepContext) -> JobResult:  # pragma: no cover
        raise NotImplementedError

    def _sif(self, image_key: str) -> str:
        entry = self.containers.get(image_key)
        if not entry or not entry.get("sif"):
            raise KeyError(f"No .sif configured for '{image_key}' in containers.yaml")
        return entry["sif"]

    def _binds(self, image_key: str) -> list[str]:
        """User-configured host:container mounts for this image (e.g. model weights).

        containers.yaml:  rfdiffusion: {sif: ..., binds: ["/host/weights:/model"]}
        """
        entry = self.containers.get(image_key) or {}
        return list(entry.get("binds", []))

    # Fixed in-container mountpoints. Deep host paths (e.g. /home/you/proj/runs/<id>) often
    # can't be created as bind targets inside an image, so we mount at simple, always-creatable
    # paths and rewrite the commands to match.
    WORK_MNT = "/work"      # <- run_dir (all artifacts: backbones, sequences, …)
    SKILL_MNT = "/skill"    # <- the active skill folder (bundled scripts)
    INPUT_MNT = "/inputs"   # <- the target PDB's directory (if it lives outside run_dir)

    def _target_dir(self, ctx) -> str | None:
        """Host directory of the target PDB, IF the target is a real file on the host.

        If target_pdb is an in-container path the user manages via their own `binds`
        (e.g. target_pdb: /data/x.pdb with a "/host/pdb:/data" bind), it won't exist on the
        host — so we leave it untouched (no /inputs mount, no translation).
        """
        tp = ctx.target_pdb
        if not tp or not os.path.isabs(tp) or not os.path.exists(tp):
            return None
        tdir = os.path.dirname(os.path.abspath(tp))
        if tdir.startswith(os.path.abspath(ctx.run_dir)):
            return None                                  # already covered by /work
        return tdir

    def _mounts(self, ctx) -> list[tuple[str, str]]:
        """(host, container) bind pairs with FIXED mountpoints."""
        pairs = [(os.path.abspath(ctx.run_dir), self.WORK_MNT)]
        if ctx.skill_dir:
            pairs.append((os.path.abspath(ctx.skill_dir), self.SKILL_MNT))
        td = self._target_dir(ctx)
        if td:
            pairs.append((td, self.INPUT_MNT))
        return pairs

    def _translate(self, token: str, ctx) -> str:
        """Rewrite host paths in a command token to their in-container mountpoints."""
        td = self._target_dir(ctx)
        if td:
            token = token.replace(td, self.INPUT_MNT)
        if ctx.skill_dir:
            token = token.replace(os.path.abspath(ctx.skill_dir), self.SKILL_MNT)
            token = token.replace(ctx.skill_dir, self.SKILL_MNT)
        token = token.replace(os.path.abspath(ctx.run_dir), self.WORK_MNT)
        token = token.replace(ctx.run_dir, self.WORK_MNT)
        return token

    def _materialize(self, spec: JobSpec, ctx) -> list[str]:
        """In-container argv to hand apptainer.

        A multi-command shell step (`bash -c "<a> ; <b> ; …"`) is written to a script file
        in the step's out_dir and invoked as `bash /work/<sid>/_step.sh`. This is the robust
        fix for the ';'-leak: passing a long ';'-separated string as a bare `bash -c` argument
        lets every command after the first ';' escape into the OUTER shell (running outside the
        container). A script file has no such quoting/escaping hazard.
        """
        cmd = [self._translate(t, ctx) for t in spec.command]
        if len(cmd) >= 3 and cmd[0] == "bash" and cmd[1] in ("-c", "-lc"):
            host_sh = os.path.join(ctx.out_dir, "_step.sh")
            with open(host_sh, "w") as fh:
                fh.write("#!/bin/bash\n" + cmd[2].replace(" ; ", "\n") + "\n")
            return ["bash", self._translate(host_sh, ctx)]
        return cmd

    @staticmethod
    def _collect(out_dir: str, patterns: list[str]) -> list[str]:
        found: list[str] = []
        for pat in patterns:
            found += sorted(glob.glob(os.path.join(out_dir, pat)))
        return found


class LocalExecutor(Executor):
    def run(self, spec: JobSpec, ctx: StepContext) -> JobResult:
        os.makedirs(ctx.out_dir, exist_ok=True)
        sif = self._sif(spec.image)
        if not os.path.exists(sif):
            raise FileNotFoundError(
                f"Container image for '{spec.image}' not found at {sif} — "
                f"set the real path in config/containers.yaml.")
        binds = []
        for h, c in self._mounts(ctx):
            binds += ["--bind", f"{h}:{c}"]
        for b in self._binds(spec.image):                # user mounts: weights, data, …
            binds += ["--bind", b]
        inner = self._materialize(spec, ctx)
        nv = ["--nv"] if spec.gpus else []               # GPU binds only when needed
        cmd = ["apptainer", "exec", *nv, *binds, sif, *inner]
        handle = uuid.uuid4().hex[:8]
        proc = subprocess.run(cmd, cwd=ctx.out_dir, capture_output=True, text=True,
                              timeout=spec.timeout_min * 60)
        status = "completed" if proc.returncode == 0 else "failed"
        return JobResult(handle, status, ctx.out_dir,
                         self._collect(ctx.out_dir, spec.outputs),
                         proc.returncode, (proc.stdout + proc.stderr)[-4000:])


class SlurmExecutor(Executor):
    def run(self, spec: JobSpec, ctx: StepContext) -> JobResult:
        os.makedirs(ctx.out_dir, exist_ok=True)
        sif = self._sif(spec.image)
        if not os.path.exists(sif):
            raise FileNotFoundError(
                f"Container image for '{spec.image}' not found at {sif} — "
                f"set the real path in config/containers.yaml.")
        inner = " ".join(shlex.quote(t) for t in self._materialize(spec, ctx))
        parts = [f"{h}:{c}" for h, c in self._mounts(ctx)] + self._binds(spec.image)
        bind = ",".join(parts)
        nv = "--nv " if spec.gpus else ""                # GPU binds only when needed
        gres = f"#SBATCH --gres=gpu:{spec.gpus}\n" if spec.gpus else ""
        script = (
            f"#!/bin/bash\n#SBATCH -p {self.settings.get('partition', 'gpu')}\n"
            f"{gres}#SBATCH --mem={spec.mem_gb}G\n"
            f"#SBATCH -t {self.settings.get('time', '04:00:00')}\n"
            f"#SBATCH -o {ctx.out_dir}/slurm-%j.out\n"
            f"apptainer exec {nv}--bind {bind} {sif} {inner}\n"
        )
        sbatch = os.path.join(ctx.out_dir, "job.sbatch")
        with open(sbatch, "w") as fh:
            fh.write(script)
        # TODO(prod): submit with `sbatch --parsable`, then poll `sacct`/`squeue`
        #   from the workflow engine instead of blocking here. Left as a no-network
        #   stub so the scaffold imports cleanly off-cluster.
        out = subprocess.run(["sbatch", "--parsable", sbatch],
                             capture_output=True, text=True)
        if out.returncode != 0:
            return JobResult("none", "failed", ctx.out_dir, [], out.returncode, out.stderr)
        job_id = out.stdout.strip()
        while self._squeue_active(job_id):
            time.sleep(self.settings.get("poll_s", 30))
        return JobResult(job_id, "completed", ctx.out_dir,
                         self._collect(ctx.out_dir, spec.outputs))

    @staticmethod
    def _squeue_active(job_id: str) -> bool:
        r = subprocess.run(["squeue", "-h", "-j", job_id], capture_output=True, text=True)
        return bool(r.stdout.strip())


class MockExecutor(Executor):
    """No compute. Fabricates outputs so the DAG can be tested without a GPU."""
    def __init__(self, containers=None, settings=None, n_designs: int = 12, seed: int = 0):
        super().__init__(containers or {}, settings)
        self.n = n_designs
        random.seed(seed)

    def run(self, spec: JobSpec, ctx: StepContext) -> JobResult:
        os.makedirs(ctx.out_dir, exist_ok=True)
        for pat in spec.outputs:
            if pat.endswith(".json"):
                self._fake_metrics(os.path.join(ctx.out_dir, pat))
            elif pat.endswith(".tsv"):
                self._fake_pymol_tsv(os.path.join(ctx.out_dir, pat))
            else:
                ext = pat.split(".")[-1]
                for i in range(self.n):
                    open(os.path.join(ctx.out_dir, f"design_{i:03d}.{ext}"), "w").close()
        return JobResult(uuid.uuid4().hex[:8], "completed", ctx.out_dir,
                         self._collect(ctx.out_dir, spec.outputs), 0, "MOCK")

    def _fake_pymol_tsv(self, path: str) -> None:
        cols = ["pdb", "binder_len", "specificity_pct", "bsa", "hbonds",
                "clashes", "iface_plddt", "hotspots_hit", "keep", "error"]
        with open(path, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for i in range(self.n):
                row = [f"design_{i:03d}.pdb", random.randint(55, 110),
                       round(random.uniform(70, 98), 1), round(random.uniform(500, 1100), 1),
                       random.randint(1, 8), random.randint(0, 10),
                       round(random.uniform(70, 92), 1), random.randint(0, 5), 1, ""]
                fh.write("\t".join(str(x) for x in row) + "\n")

    def _fake_metrics(self, path: str) -> None:
        recs = [{
            "design": f"design_{i:03d}",
            "plddt_monomer": round(random.uniform(70, 95), 1),
            "plddt_complex": round(random.uniform(70, 95), 1),
            "ipsae": round(random.uniform(0.45, 0.92), 3),
            "pdockq2": round(random.uniform(0.05, 0.5), 3),
            "lis": round(random.uniform(0.2, 0.6), 3),
            "rmsd": round(random.uniform(0.4, 1.8), 2),
            "clashes": random.choice([0, 0, 0, 0, 1, 3]),
            # pilot_filter fields
            "quality_score": round(random.uniform(10, 60), 1),
            "hotspot_contacts": random.randint(0, 5),
            "radius_gyration": round(random.uniform(10, 18), 1),
            # pymol_triage interface fields
            "specificity_pct": round(random.uniform(60, 99), 1),
            "bsa": round(random.uniform(400, 1100), 1),
            "hbonds": random.randint(0, 8),
            "iface_plddt": round(random.uniform(65, 92), 1),
            "hotspots_hit": random.randint(0, 5),
        } for i in range(self.n)]
        with open(path, "w") as fh:
            json.dump(recs, fh, indent=2)


EXECUTORS = {"local": LocalExecutor, "slurm": SlurmExecutor, "mock": MockExecutor}
