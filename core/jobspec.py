"""Job descriptions and results shared by all executors."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class StepContext:
    """Filesystem context handed to a skill's build() at runtime."""
    run_dir: str          # <runs>/<run_id>  (bind-mounted into the container at /work)
    out_dir: str          # <runs>/<run_id>/<step_id>  — write outputs here
    prev_dir: str | None  # workdir of the upstream step (inputs live here)
    target_pdb: str | None = None
    skill_dir: str | None = None    # skills/<name>/ — bound in at /skill
    target: dict | None = None      # the design problem: chains, region, hotspots, thresholds
    containers: dict | None = None  # containers.yaml — in-container paths for this image


@dataclass
class JobSpec:
    image: str                                        # container key (see containers.yaml)
    command: list[str] = field(default_factory=list)  # argv executed *inside* the container
    tasks: list[list[str]] = field(default_factory=list)  # fan-out: one argv per array task
    outputs: list[str] = field(default_factory=list)  # globs collected from out_dir
    gpus: int = 1
    gpu_type: str | None = None   # Optional resource type override
    cpus: int = 4
    mem_gb: int = 32
    walltime_min: int = 240                           # -> sbatch -t
    timeout_min: int = 240                            # local subprocess timeout
    throttle: int = 8                                 # max concurrent array tasks
    env: dict[str, str] = field(default_factory=dict)
    name: str = "job"
    # Optional per-step overrides.
    partition: str | None = None      # -> sbatch -p, overriding the profile
    nodelist: str | None = None       # -> sbatch -w (a HARD placement; use only when the
                                      #    node is genuinely the point, e.g. node-local data)
    extra_binds: list[str] = field(default_factory=list)   # additional apptainer --bind

    def __post_init__(self) -> None:
        if not self.command and not self.tasks:
            raise ValueError(f"JobSpec '{self.name}' has neither command nor tasks")

    @property
    def argv_list(self) -> list[list[str]]:
        """Normalised view: always a list of argv, whether fan-out or single."""
        return self.tasks if self.tasks else [self.command]

    @property
    def is_array(self) -> bool:
        return bool(self.tasks)


@dataclass
class JobResult:
    handle: str
    status: str                                   # "completed" | "failed" | "running"
    out_dir: str
    outputs: list[str] = field(default_factory=list)
    returncode: int = 0
    log: str = ""
    n_tasks: int = 1
    n_failed: int = 0
