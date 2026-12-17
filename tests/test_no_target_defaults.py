#!/usr/bin/env python3
"""No target-specific constant may be a default anywhere in the framework.

A default epitope region or hotspot set is the most dangerous kind of bug this codebase
can have: it does not raise, it silently scores a NEW target's designs against a PAST
target's residues and reports a confident, meaningless specificity number. A campaign
can be run and submitted on those numbers.

Residue numbers must arrive from the target spec, or the step must refuse to run.
"""
from __future__ import annotations
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SEARCH_DIRS = ("skills", "core", "bin")
SKIP_PARTS = ("IPSAE", "__pycache__")

# A default that looks like a residue list ("24,28,32") or a residue span ("21-55").
RESIDUE_LIST = re.compile(r'default\s*=\s*["\'](\d+(?:\s*,\s*\d+){1,})["\']')
RESIDUE_SPAN = re.compile(r'["\'](\d{2,4}-\d{2,4})["\']')
# get()/flag() fallbacks carrying a span, e.g. .get("region", "21-55")
GET_SPAN = re.compile(r'(?:get|_flag)\(\s*["\'][^"\']*["\']\s*,\s*["\'](\d{2,4}-\d{2,4})["\']')


def _py_files():
    for d in SEARCH_DIRS:
        for root, _, files in os.walk(os.path.join(ROOT, d)):
            if any(p in root for p in SKIP_PARTS):
                continue
            for f in files:
                if f.endswith(".py"):
                    yield os.path.join(root, f)


def test_no_residue_defaults():
    offenders = []
    for path in _py_files():
        rel = os.path.relpath(path, ROOT)
        with open(path) as fh:
            for i, line in enumerate(fh, 1):
                code = line.split("#")[0]          # ignore comments/docstring prose
                if not code.strip():
                    continue
                for rx, what in ((RESIDUE_LIST, "residue-list default"),
                                 (GET_SPAN, "residue-span fallback")):
                    m = rx.search(code)
                    if m:
                        offenders.append(f"{rel}:{i}  {what}: {m.group(1)!r}")
    assert not offenders, (
        "target-specific constants used as defaults:\n  " + "\n  ".join(offenders)
        + "\n\nThese must come from the target spec, or the step must refuse to run.")
    print(f"OK  no residue-list or region-span defaults in {', '.join(SEARCH_DIRS)}/")


def test_triage_requires_region():
    """The triage script must refuse to run without --region."""
    src = open(os.path.join(ROOT, "skills", "pymol_triage",
                            "triage_interface_pymol.py")).read()
    assert 'REGION = _flag("--region")' in src, "region must have no default"
    assert "sys.exit(" in src and "--region is required" in src, \
        "missing --region must exit with a clear message, not fall back"
    print("OK  pymol triage refuses to run without an explicit --region")


if __name__ == "__main__":
    test_no_residue_defaults()
    test_triage_requires_region()
    print("\nAll target-default guards passed.")
