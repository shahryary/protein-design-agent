"""Skill discovery.

A skill is a folder under skills/ containing SKILL.md (instructions the agent
reads) and run.py exposing `build(ctx, **args) -> JobSpec`. The 'analysis' skill
is the exception: it runs in-process (see skills/analysis/metrics.py) rather than
in a container, so it has no run.py and is handled directly by the runner.
"""
from __future__ import annotations
import importlib.util
import os

SKILLS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "skills")


def load_build(skill_name: str):
    path = os.path.join(SKILLS_DIR, skill_name, "run.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"skill '{skill_name}' has no run.py at {path}")
    spec = importlib.util.spec_from_file_location(f"skills.{skill_name}.run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build"):
        raise AttributeError(f"skill '{skill_name}' run.py must define build(ctx, **args)")
    return mod.build
