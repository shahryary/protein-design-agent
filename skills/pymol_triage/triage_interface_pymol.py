#!/usr/bin/env python3
import os, sys, glob, math, json
from pathlib import Path

# ---- CLI ----
if len(sys.argv) < 2:
    print("Usage: pymol -cq triage_interface_pymol.py -- <pdb_dir> [out_tsv]")
    sys.exit(1)
pdb_dir = sys.argv[1]
out_tsv = sys.argv[2] if len(sys.argv) > 2 else "stage1_interface_report.tsv"

# ---- PyMOL ----
import pymol
from pymol import cmd
pymol.finish_launching(['pymol','-qc'])

# Config — read from CLI flags (passed by the pymol_triage skill from the target spec),
# falling back to the original Nipah 8XPY defaults so the script still runs standalone.
def _flag(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

TARGET_CHAIN = _flag("--target-chain", "A")
BINDER_CHAIN = _flag("--binder-chain", "B")
REGION       = _flag("--region", "490-570")
HOTSPOTS     = [int(x) for x in _flag("--hotspots", "496,504,507,530,533").split(",") if x.strip()]

INTERFACE_CUTOFF = 4.5
HOTSPOT_CUTOFF = 5.0

# Keep thresholds (tune here)
MIN_LEN, MAX_LEN = 50, 120
MIN_SPECIFICITY = 80.0
MIN_BSA = 600.0                      # Å^2
MIN_HBONDS = 3
MAX_CLASHES = 40                     # heavy-atom close-contacts < 2.2Å
MIN_IFACE_PLDDT = 75.0               # mean pLDDT on interface CA

def get_area(selection):
    cmd.set("dot_solvent", 1)
    cmd.set("dot_density", 3)
    return cmd.get_area(selection)

def calc_bsa(obj):
    a_t = get_area(f"{obj} and chain {TARGET_CHAIN}")
    a_b = get_area(f"{obj} and chain {BINDER_CHAIN}")
    a_c = get_area(obj)
    return (a_t + a_b) - a_c

def count_hbonds(obj):
    """
    Count H-bond-like pairs between binder (B) and target (A) using geometry.
    We avoid creating distance objects (which can break count_atoms in PyMOL 2.6).
    """
    # Tighten/loosen as you like:
    cutoff = 3.2   # Å
    angle  = 40    # degrees

    # donors/acceptors selections
    selB_d = f"({obj} and chain {BINDER_CHAIN} and (elem N or elem O))"
    selA_a = f"({obj} and chain {TARGET_CHAIN} and (elem N or elem O))"

    # PyMOL can score H-bonds with find_pairs mode=0 (distance only) or mode=1 (angle too).
    # Angle-based needs donor/acceptor flags; on predictions these are often absent, so we use distance-only heuristics:
    pairs = cmd.find_pairs(selB_d, selA_a, mode=0, cutoff=cutoff)
    # pairs is a list of ((model, index1), (model, index2)) tuples
    return len(pairs)

def count_clashes(obj):
    """
    Count close contacts (<2.2 Å) between heavy atoms across the interface.
    Again, no distance objects; use find_pairs.
    """
    cutoff = 2.2   # Å
    selB_hvy = f"({obj} and chain {BINDER_CHAIN} and not elem H)"
    selA_hvy = f"({obj} and chain {TARGET_CHAIN} and not elem H)"
    pairs = cmd.find_pairs(selB_hvy, selA_hvy, mode=0, cutoff=cutoff)
    return len(pairs)


def mean_plddt(obj, sel):
    vals=[]
    cmd.iterate_state(1, f"{sel} and name CA and {obj}",
                      "vals.append(b)", space=locals())
    return sum(vals)/len(vals) if vals else 0.0

def analyze(pdb_path):
    obj = Path(pdb_path).stem.replace(".","_").replace("-","_")
    cmd.load(pdb_path, obj)

    # sanity
    if cmd.count_atoms(f"{obj} and chain {BINDER_CHAIN}") == 0:
        cmd.delete(obj); return None, "no_chain_B"

    # align target chain to itself (no external ref needed)
    # build selections
    iface_in  = f"{obj} and chain {BINDER_CHAIN} within {INTERFACE_CUTOFF} of ({obj} and chain {TARGET_CHAIN} and resi {REGION})"
    iface_out = f"{obj} and chain {BINDER_CHAIN} within {INTERFACE_CUTOFF} of ({obj} and chain {TARGET_CHAIN} and not resi {REGION})"

    in_ct  = cmd.count_atoms(f"{iface_in} and name CA")
    out_ct = cmd.count_atoms(f"{iface_out} and name CA")
    total_iface = in_ct + out_ct
    specificity = 100.0 * (in_ct/total_iface) if total_iface>0 else 0.0

    # hotspots
    hs_hits = 0
    hs_map = {}
    for h in HOTSPOTS:
        sel = f"{obj} and chain {BINDER_CHAIN} within {HOTSPOT_CUTOFF} of ({obj} and chain {TARGET_CHAIN} and resi {h})"
        ct = cmd.count_atoms(f"{sel} and name CA")
        hs_map[h] = ct
        if ct>0: hs_hits += 1

    # pLDDT on interface (B-factor)
    iface_sel = f"({iface_in})"
    iface_plddt = mean_plddt(obj, iface_sel)

    # BSA / H-bonds / Clashes / length
    bsa = calc_bsa(obj)
    hb  = count_hbonds(obj)
    cl  = count_clashes(obj)
    blen = cmd.count_atoms(f"{obj} and chain {BINDER_CHAIN} and name CA")

    keep = int(
        (MIN_LEN <= blen <= MAX_LEN) and
        (specificity >= MIN_SPECIFICITY) and
        (bsa >= MIN_BSA) and
        (hb >= MIN_HBONDS) and
        (cl <= MAX_CLASHES) and
        (iface_plddt >= MIN_IFACE_PLDDT)
    )

    row = {
        "pdb": pdb_path,
        "binder_len": blen,
        "specificity_pct": round(specificity,1),
        "bsa": round(bsa,1),
        "hbonds": hb,
        "clashes": cl,
        "iface_plddt": round(iface_plddt,1),
        "hotspots_hit": hs_hits,
        **{f"hs_{k}": v for k,v in hs_map.items()},
        "keep": keep
    }
    cmd.delete(obj)
    return row, None

rows=[]
for p in sorted(glob.glob(os.path.join(pdb_dir, "*.pdb"))):
    r, err = analyze(p)
    if r: rows.append(r)
    else: rows.append({"pdb":p, "keep":0, "error": err or "failed"})

# dump TSV
cols = ["pdb","binder_len","specificity_pct","bsa","hbonds","clashes","iface_plddt","hotspots_hit"] + \
       [f"hs_{h}" for h in HOTSPOTS] + ["keep","error"]
with open(out_tsv,"w") as w:
    w.write("\t".join(cols)+"\n")
    for r in rows:
        w.write("\t".join(str(r.get(c,"")) for c in cols)+"\n")

# keep list for next stage
with open("keep_stage1_all.txt","w") as w:
    for r in rows:
        if r.get("keep",0)==1:
            w.write(r["pdb"]+"\n")
