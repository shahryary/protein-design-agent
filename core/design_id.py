"""Use one identifier across steps, preserving dots inside design names."""
from __future__ import annotations
import os
import re

# Only these are treated as file extensions. `os.path.splitext` must NOT be used here:
# design names carry the ProteinMPNN sampling temperature (e.g. "…-T_0.12-sample_5"), and
# splitext would cut at that dot and truncate the id to "…-T_0".
_EXTENSIONS = (".pdb", ".cif", ".mmcif", ".json", ".npz", ".a3m", ".fasta", ".fa", ".tsv")

# Ordered: the most specific suffix first. Each strips everything from the match on.
_SUFFIXES = (
    r"_scores_rank_\d+.*$",                 # ColabFold score json
    r"_(?:un)?relaxed_rank_\d+.*$",         # ColabFold predicted pdb (relaxed/unrelaxed)
    r"_rank_\d+.*$",                        # bare rank form
    r"_predicted_aligned_error.*$",         # PAE json
    r"_boltz2?$",                           # Boltz output rename
)


def design_id(name: str) -> str:
    """Canonical id for a design, from any step's filename or record name."""
    if not name:
        return ""
    out = os.path.basename(str(name))
    for ext in _EXTENSIONS:
        if out.lower().endswith(ext):
            out = out[: -len(ext)]
            break
    for pat in _SUFFIXES:
        out = re.sub(pat, "", out)
    return out
