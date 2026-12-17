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

# Config — read from CLI flags, passed by the pymol_triage skill from the target spec.
#
# `--region` has NO default on purpose. It previously fell back to a specific past
# campaign's epitope, which meant a run that forgot to pass one scored every design's
# "specificity" against the wrong residues and reported a confident, meaningless number.
# A target-specific constant must never be a default in a target-agnostic script.
def _flag(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

# --target-chain MAY NAME SEVERAL CHAINS, e.g. "AB". A composite epitope spanning two protomers
# (TNF-alpha's receptor site sits between subunits) has target residues on more than one chain, and
# scoring only the first would measure the interface against half the epitope and silently report a
# low specificity for a design that is in fact sitting exactly where it was asked to.
TARGET_CHAINS = [c for c in _flag("--target-chain", "A") if c.strip()] or ["A"]
TARGET_CHAIN = TARGET_CHAINS[0]            # the chain unqualified residue numbers belong to
TARGET_SEL = "chain " + "+".join(TARGET_CHAINS)    # PyMOL multi-chain selection
BINDER_CHAIN = _flag("--binder-chain", "B")

REGION = _flag("--region")
if not REGION:
    sys.exit("triage: --region is required (the target's truncation span). "
             "Set `region:` on the target spec / panel member.")
try:
    REGION_START = int(str(REGION).split("-")[0])
except ValueError:
    sys.exit(f"triage: --region {REGION!r} must start with a residue number, e.g. 286-456")

# Hotspots MAY legitimately be empty (a target with no chosen hotspots scores 0 hits);
# what must not happen is inheriting someone else's.
def _parse_resi(spec):
    """"A91,B144,320" -> [("A",91),("B",144),(TARGET_CHAIN,320)].

    A bare number means the FIRST target chain, which is how every single-chain target has always
    been written. A chain letter is required once the epitope spans protomers -- an unqualified
    "144" would otherwise be scored on chain A when it belongs to chain B, which reads as a design
    missing its epitope rather than as a mis-specified input.
    """
    out = []
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok[0].isalpha():
            ch, num = tok[0], tok[1:]
        else:
            ch, num = TARGET_CHAIN, tok
        if ch not in TARGET_CHAINS:
            sys.exit(f"triage: residue {tok!r} names chain {ch!r}, which is not among the target "
                     f"chains {TARGET_CHAINS}. Check --target-chain.")
        try:
            out.append((ch, int(num)))
        except ValueError:
            sys.exit(f"triage: cannot parse residue {tok!r}; expected e.g. 320 or A91")
    return out


HOTSPOTS = _parse_resi(_flag("--hotspots", ""))
# Panel identity: which target this batch of complexes was predicted against, and whether
# binding it is desired. Emitted as columns so the panel gate can tell "design D vs the
# human ortholog" from "design D vs the counter-target".
MEMBER       = _flag("--member", "")
ROLE         = _flag("--role", "positive")

INTERFACE_CUTOFF = 4.5
HOTSPOT_CUTOFF = 5.0
EPITOPE_CUTOFF = 8.0                 # binder CA within this of an epitope residue counts as on-patch

# The epitope PATCH that specificity is measured against — NOT the truncation span. Defaults to
# the hotspots, which is what defines the intended binding site; `--epitope` can widen it
# (e.g. the full conserved patch) when the hotspots are only its core.
EPITOPE = _parse_resi(_flag("--epitope", "")) or list(HOTSPOTS)
if not EPITOPE:
    sys.exit("triage: specificity needs an epitope patch — pass --hotspots or --epitope. "
             "Without one, 'specificity' would be measured against the whole target and be "
             "100% for anything that touches it.")

# Keep thresholds (tune here)
#
# LENGTH BOUNDS ARE FLAGS, AND THEY DEFAULT TO THE COMPETITION'S CHAIN LIMITS (10-250 aa) —
# deliberately NOT to whatever the current campaign's binder_len happens to be. A hardcoded
# `MAX_LEN = 120` (from the 55-90 aa era) survived into the 100-140 aa `expand` run on
# 2026-10-05 and auto-failed 3,538 of 7,084 designs — exactly 50% — on length alone, unseen.
# `keep` came back 1 of 7,084, which is indistinguishable from a real negative. Bound the gate
# by the RULE, not by a campaign constant, and narrow it per-run with --min-len/--max-len only
# when that is actually intended.
MIN_LEN = int(_flag("--min-len", "10"))
MAX_LEN = int(_flag("--max-len", "250"))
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
    """Buried surface area = (SASA of each chain ALONE) - (SASA of the complex).

    The isolated areas must be measured on SEPARATE OBJECTS. `cmd.get_area("<obj> and chain
    A")` does NOT give chain A's unbound area — it sums the area of chain A's atoms *within
    the complex*, i.e. already occluded by chain B. So the old code computed
    (bound_A + bound_B) - complex, which is ~0 by construction: measured on real predicted
    complexes it returned -0.4 to -1.2 A^2 (small negatives = numerical noise) for every
    design, and `panel_gate`'s `bsa >= 500` then rejected everything.
    """
    ta, ba = f"{obj}_tgt_only", f"{obj}_bnd_only"
    cmd.create(ta, f"{obj} and {TARGET_SEL}")
    cmd.create(ba, f"{obj} and chain {BINDER_CHAIN}")
    try:
        a_t = get_area(ta)
        a_b = get_area(ba)
        a_c = get_area(obj)
        return (a_t + a_b) - a_c
    finally:
        cmd.delete(ta)
        cmd.delete(ba)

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
    selA_a = f"({obj} and {TARGET_SEL} and (elem N or elem O))"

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
    selA_hvy = f"({obj} and {TARGET_SEL} and not elem H)"
    pairs = cmd.find_pairs(selB_hvy, selA_hvy, mode=0, cutoff=cutoff)
    return len(pairs)


def mean_plddt(obj, sel):
    vals=[]
    cmd.iterate_state(1, f"{sel} and name CA and {obj}",
                      "vals.append(b)", space=locals())
    return sum(vals)/len(vals) if vals else 0.0

def _resi_offset(obj):
    """PDB-numbering -> this file's numbering for the target chain.

    ColabFold RENUMBERS each chain from 1, so a target truncated at PDB 286-456 comes back as
    1-171 while `--region`/`--hotspots` are given in PDB numbering. `resi 286-456` then selects
    NOTHING: measured on real complexes every design scored specificity 0.0, hotspots_hit 0 and
    iface_plddt 0.0, and `panel_gate`'s `specificity_pct >= 70` rejected all of them — a
    campaign-ending result indistinguishable from "no design binds".

    Detected rather than assumed: if the chain's own numbering already covers the region we are
    asked about, the offset is 0; otherwise it is whatever shifts the chain's first residue onto
    REGION_START. Returns (offset, note).
    """
    offs, notes = {}, []
    for ch in TARGET_CHAINS:
        nums = []
        cmd.iterate(f"{obj} and chain {ch} and name CA",
                    "nums.append(resv)", space={"nums": nums})
        if not nums:
            offs[ch] = 0; notes.append(f"{ch}:no CA"); continue
        lo, hi = min(nums), max(nums)
        # EACH CHAIN IS RENUMBERED FROM 1 INDEPENDENTLY, so the offset is per chain, not global.
        # With a two-protomer target both come back as 1-152 and a single shared offset would be
        # right for one chain and wrong for the other -- silently scoring the second protomer's
        # hotspots at the wrong residues.
        if lo <= REGION_START <= hi:
            offs[ch] = 0; notes.append(f"{ch}:native {lo}-{hi}")
        else:
            offs[ch] = REGION_START - lo; notes.append(f"{ch}:{lo}-{hi} off {REGION_START - lo}")
    return offs, "; ".join(notes)


def _resi_sel(obj, items, offs):
    """PyMOL selection for a list of (chain, resi), each shifted by its own chain's offset."""
    by = {}
    for ch, r in items:
        by.setdefault(ch, []).append(str(r - offs.get(ch, 0)))
    if not by:
        return f"{obj} and none"
    return "(" + " or ".join(f"({obj} and chain {ch} and resi {'+'.join(v)})"
                             for ch, v in by.items()) + ")"


def analyze(pdb_path):
    obj = Path(pdb_path).stem.replace(".","_").replace("-","_")
    cmd.load(pdb_path, obj)

    # sanity
    if cmd.count_atoms(f"{obj} and chain {BINDER_CHAIN}") == 0:
        cmd.delete(obj); return None, "no_chain_B"

    offs, _note = _resi_offset(obj)
    epi_sel = _resi_sel(obj, EPITOPE, offs)

    # Specificity = what fraction of the binder's interface sits on the EPITOPE PATCH.
    #
    # It used to be "inside REGION vs outside REGION", with REGION = the truncation span
    # (286-456) — i.e. the WHOLE target chain. `not resi REGION` is then empty by
    # construction, so with correct numbering the answer is 100% for anything touching the
    # target, and with the renumbering bug above it was 0% for everything. Neither measures
    # what the counter-screen needs. Measured 2026-09-30, this matters: the top-ipTM design
    # (0.84) contacts target residues 323-409 while its DESIGN contacts 292-320 — AF2 docked
    # it confidently onto a different face. Only an epitope-relative number catches that.
    # The numerator must be a SUBSET of the denominator, so `iface_in` is the interface
    # INTERSECTED with the epitope neighbourhood — not an independent 8 A shell. Measuring the
    # two shells separately let specificity exceed 100% (observed 107%, 133%, even 1950%),
    # because the 8 A epitope shell catches binder atoms the 4.5 A interface shell does not.
    iface_all = (f"({obj} and chain {BINDER_CHAIN} and name CA) within {INTERFACE_CUTOFF} "
                 f"of ({obj} and {TARGET_SEL})")
    iface_in  = (f"({iface_all}) within {EPITOPE_CUTOFF} of {epi_sel}")

    total_iface = cmd.count_atoms(f"({iface_all})")
    in_ct = cmd.count_atoms(f"({iface_in})")
    specificity = 100.0 * (in_ct/total_iface) if total_iface>0 else 0.0

    # hotspots
    hs_hits = 0
    hs_map = {}
    for ch, h in HOTSPOTS:
        one = _resi_sel(obj, [(ch, h)], offs)
        sel = f"{obj} and chain {BINDER_CHAIN} within {HOTSPOT_CUTOFF} of {one}"
        ct = cmd.count_atoms(f"{sel} and name CA")
        hs_map[f"{ch}{h}"] = ct
        if ct>0: hs_hits += 1

    # pLDDT on interface (B-factor)
    iface_sel = f"({iface_all})"    # pLDDT over the WHOLE interface, not just the epitope part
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
       [f"hs_{c}{h}" for c, h in HOTSPOTS] + ["keep","error"]
if MEMBER:
    cols = ["member","role"] + cols
    for r in rows:
        r["member"], r["role"] = MEMBER, ROLE
with open(out_tsv,"w") as w:
    w.write("\t".join(cols)+"\n")
    for r in rows:
        w.write("\t".join(str(r.get(c,"")) for c in cols)+"\n")

# keep list for next stage
with open("keep_stage1_all.txt","w") as w:
    for r in rows:
        if r.get("keep",0)==1:
            w.write(r["pdb"]+"\n")

# Per-criterion rejection tally. A low keep count is ambiguous on its own — it reads the same
# whether the designs are bad or a threshold is mis-set for this pool (see the MAX_LEN note
# above). Printing which criterion did the killing makes that distinguishable without having
# to re-derive it from the TSV by hand.
scored = [r for r in rows if not r.get("error")]
if scored:
    checks = {
        f"len {MIN_LEN}-{MAX_LEN}":              lambda r: MIN_LEN <= r["binder_len"] <= MAX_LEN,
        f"specificity >= {MIN_SPECIFICITY}":     lambda r: r["specificity_pct"] >= MIN_SPECIFICITY,
        f"bsa >= {MIN_BSA}":                     lambda r: r["bsa"] >= MIN_BSA,
        f"hbonds >= {MIN_HBONDS}":               lambda r: r["hbonds"] >= MIN_HBONDS,
        f"clashes <= {MAX_CLASHES}":             lambda r: r["clashes"] <= MAX_CLASHES,
        f"iface_plddt >= {MIN_IFACE_PLDDT}":     lambda r: r["iface_plddt"] >= MIN_IFACE_PLDDT,
    }
    n = len(scored)
    kept = sum(1 for r in scored if r.get("keep", 0) == 1)
    print(f"triage[{MEMBER or 'single'}]: {kept}/{n} kept, {len(rows)-n} errored")
    for label, fn in checks.items():
        passed = sum(1 for r in scored if fn(r))
        # "sole blocker" = designs this criterion alone excluded; if it is large, this
        # criterion is what set the keep count.
        only = sum(1 for r in scored
                   if not fn(r) and all(g(r) for lb, g in checks.items() if lb != label))
        print(f"  {label:<26} pass {passed:>6}/{n}   sole blocker for {only}")
    if kept == 0:
        print("  NOTE keep==0: check the tally above before reading this as a real negative.")
