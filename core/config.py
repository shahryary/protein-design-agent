"""Load a config/ file, layering an optional site-local override on top.

`config/<name>.yaml` is the committed template. `config/<name>.local.yaml`, if present, holds
the site's real image paths, bind mounts and scheduler settings and is gitignored, so they
never reach the repository. Mappings merge recursively; any other value in the local file
replaces the template's.
"""
from __future__ import annotations
import os
import yaml

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")


def _merge(base, over):
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            out[k] = _merge(base.get(k), v) if k in base else v
        return out
    return over


def load_config(name: str, *, local: bool = True) -> dict:
    """`load_config("containers")` -> containers.yaml merged with containers.local.yaml."""
    cfg = {}
    names = [f"{name}.yaml"]
    if local:
        names.append(f"{name}.local.yaml")
    for fname in names:
        path = os.path.join(CONFIG_DIR, fname)
        if os.path.exists(path):
            with open(path) as fh:
                data = yaml.safe_load(fh)
                if data is not None:
                    if not isinstance(data, dict):
                        raise ValueError(f"{fname} must contain a mapping")
                    cfg = _merge(cfg, data)
    return cfg
