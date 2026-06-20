"""Backend-agnostic job description and result.

A JobSpec is what a *skill* emits. It says nothing about local vs SLURM vs
cloud — an Executor translates it into a concrete invocation. `image` is a
container *key* resolved against config/containers.yaml, never a path, so the
same skill runs unchanged on every profile.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class StepContext:
    """Filesystem context handed to a skill's build() at runtime."""
    run_dir: str          # runs/<run_id>  (bind-mounted into the container)
    out_dir: str          # runs/<run_id>/<step_id>  — write outputs here
    prev_dir: str | None  # workdir of the upstream step (inputs live here)
    target_pdb: str | None = None
    skill_dir: str | None = None  # skills/<name>/ — bound in so bundled scripts are reachable
    target: dict | None = None    # the design problem: chains, region, hotspots, thresholds…
    containers: dict | None = None  # containers.yaml — lets a skill read its in-container paths


@dataclass
class JobSpec:
    image: str                                    # container key (see containers.yaml)
    command: list[str]                            # argv executed *inside* the container
    outputs: list[str] = field(default_factory=list)  # globs to collect from out_dir
    gpus: int = 1
    mem_gb: int = 32
    timeout_min: int = 120
    env: dict[str, str] = field(default_factory=dict)
    name: str = "job"


@dataclass
class JobResult:
    handle: str
    status: str                                   # "completed" | "failed"
    out_dir: str
    outputs: list[str] = field(default_factory=list)
    returncode: int = 0
    log: str = ""
