#!/usr/bin/env python3
"""Convert reference coordinates and paired sequences to initial-guess PDB files."""
from __future__ import annotations
import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.design_id import design_id                                      # noqa: E402
from skills.his_switch.his_switch_positions import virtual_cb             # noqa: E402

THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
         "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
         "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
         "W": "TRP", "Y": "TYR"}


def kabsch(P, Q):
    """Rotation+translation taking P onto Q (both N x 3)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def read_residues(path, chain=None, lo=None, hi=None):
    """[(resnum, resname, {atom: xyz})] in file order, for one chain."""
    out, seen = [], {}
    for l in open(path):
        if not (l.startswith("ATOM") or l.startswith("HETATM")):
            continue
        if l[16] not in (" ", "A"):               # keep only altloc blank/A
            continue
        ch = l[21]
        if chain is not None and ch != chain:
            continue
        try:
            rn = int(l[22:26])
            xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        except ValueError:
            continue
        if lo is not None and not (lo <= rn <= hi):
            continue
        key = (ch, rn, l[26])
        if key not in seen:
            seen[key] = {}
            out.append((rn, l[17:20].strip(), seen[key]))
        seen[key].setdefault(l[12:16].strip(), xyz)
    return out


def fasta_pairs(path):
    """{design_id: (target_seq, binder_seq)} from a `>id\\n<t>:<b>` fasta."""
    out, name = {}, None
    for l in open(path):
        l = l.strip()
        if not l:
            continue
        if l.startswith(">"):
            name = design_id(l[1:])
        elif name and ":" in l:
            t, b = l.split(":")[:2]
            out[name] = (t, b)
            name = None
    return out


def backbone_of(d):
    return re.sub(r"_T\d+p\d+_s\d+$", "", design_id(d))


def atom_line(n, a, rname, cid, i, xyz):
    """One ATOM record in STRICT column format.

    Written out column by column on purpose. Building this as one f-string dropped the
    altLoc column (17) once, which shifted every later field one place left: the chain id
    landed in the padding and came back as a space, so both chains parsed as chain ' ' and
    the binder's residues 1..n COLLIDED with the target's. The file still looked like a PDB
    and still had the right atom count — only a read-back of chain ids showed it. Hence
    `verify_pdb` below.
    """
    name4 = f"{a:<4s}" if len(a) >= 4 else f" {a:<3s}"      # cols 13-16
    x, y, z = xyz
    return ("ATOM  "                 # 1-6
            f"{n:5d}"                # 7-11   serial
            " "                      # 12
            f"{name4}"               # 13-16  atom name
            " "                      # 17     altLoc
            f"{rname:>3s}"           # 18-20  resName
            " "                      # 21
            f"{cid}"                 # 22     chainID
            f"{i:4d}"                # 23-26  resSeq
            "    "                   # 27-30  iCode + pad
            f"{x:8.3f}{y:8.3f}{z:8.3f}"   # 31-54
            "  1.00  0.00"           # 55-66  occupancy + B
            "          "             # 67-76
            f"{a[0]:>2s}\n")         # 77-78  element


def write_pdb(path, chains):
    """chains = [(chain_id, [(resname, {atom: xyz})])], renumbered from 1."""
    order = ["N", "CA", "C", "O", "CB"]
    n = 0
    with open(path, "w") as fh:
        for cid, residues in chains:
            for i, (rname, atoms) in enumerate(residues, start=1):
                # canonical-first so N/CA/C/O/CB lead; the rest follow in input order
                names = [a for a in order if a in atoms] + \
                        [a for a in atoms if a not in order]
                for a in names:
                    n += 1
                    fh.write(atom_line(n, a, rname, cid, i, atoms[a]))
            fh.write("TER\n")
        fh.write("END\n")
    return n


def verify_pdb(path, expect):
    """Read the file back and confirm {chain: n_residues} — returns an error string or ''.

    A guess that parses to the wrong chains or the wrong residue count does not fail loudly
    downstream: AF2 would seed prev_pos from shifted coordinates and return a confident
    answer about a structure nobody built.
    """
    seen = []
    for l in open(path):
        if l.startswith("ATOM"):
            key = (l[21], int(l[22:26]))
            if not seen or seen[-1] != key:
                seen.append(key)
    got = {}
    for ch, _ in seen:
        got[ch] = got.get(ch, 0) + 1
    if got != expect:
        return f"read-back {got} != expected {expect}"
    if len(set(seen)) != len(seen):
        return "read-back found duplicate (chain, resseq) keys"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True, help="complex_input.fasta (<target>:<binder>)")
    ap.add_argument("--backbones", required=True, help="RFdiffusion output dir")
    ap.add_argument("--target-pdb", required=True, help="ABSOLUTE path, full-atom target")
    ap.add_argument("--target-region", required=True, help="e.g. 286-456")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--bb-target-chain", default="A",
                    help="target chain id inside the RFdiffusion backbone")
    ap.add_argument("--bb-binder-chain", default="B")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--only", default=None, help="comma-separated design ids (test subset)")
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.target_region.split("-")[:2])
    tgt = read_residues(args.target_pdb, args.target_chain, lo, hi)
    if not tgt:
        sys.exit(f"make_initial_guess: no residues {lo}-{hi} chain {args.target_chain} "
                 f"in {args.target_pdb}")
    tgt_ca = np.array([a["CA"] for _, _, a in tgt if "CA" in a])
    if len(tgt_ca) != len(tgt):
        sys.exit("make_initial_guess: target has residues without CA; cannot superpose")

    pairs = fasta_pairs(args.fasta)
    only = set(design_id(x) for x in args.only.split(",")) if args.only else None
    os.makedirs(args.outdir, exist_ok=True)

    made, skipped = 0, {}
    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for d, (tseq, bseq) in sorted(pairs.items()):
        if only is not None and d not in only:
            continue
        bb = os.path.join(args.backbones, backbone_of(d) + ".pdb")
        if not os.path.exists(bb):
            skip("no backbone")
            continue
        bt = read_residues(bb, args.bb_target_chain)
        bbd = read_residues(bb, args.bb_binder_chain)
        if not (bt and bbd):
            skip("backbone missing a chain")
            continue
        # --- the query defines the lengths; refuse to guess rather than pad ---
        if len(tgt) != len(tseq):
            sys.exit(f"make_initial_guess: target PDB has {len(tgt)} residues in {lo}-{hi} "
                     f"but the query target is {len(tseq)} — region/PDB mismatch, which "
                     f"would shift prev_pos by {len(tseq) - len(tgt)} residues.")
        if len(bbd) != len(bseq):
            skip(f"binder length {len(bbd)} != query {len(bseq)}")
            continue
        if len(bt) != len(tgt):
            skip(f"backbone target {len(bt)} != {len(tgt)}")
            continue

        # Superpose the real target onto THIS backbone's target chain (RFdiffusion recenters
        # and reorients, ~70 A CA RMSD to its own input, so a common frame must be built).
        bt_ca = np.array([a["CA"] for _, _, a in bt if "CA" in a])
        if len(bt_ca) != len(bt):
            skip("backbone target missing CA")
            continue
        R, t = kabsch(tgt_ca, bt_ca)
        fit = (R @ tgt_ca.T).T + t
        fit_rmsd = float(np.sqrt(((fit - bt_ca) ** 2).sum(1).mean()))
        if fit_rmsd > 1.0:
            # Both are the same crystal target, so this must be ~0. Anything else means the
            # residues were paired wrongly and the whole guess would be garbage.
            skip(f"target fit {fit_rmsd:.1f} A")
            continue

        tgt_res = []
        for (_, rname, atoms) in tgt:
            moved = {a: (R @ xyz) + t for a, xyz in atoms.items()}
            tgt_res.append((rname, moved))

        bnd_res = []
        ok = True
        for (_, _, atoms), aa in zip(bbd, bseq):
            if not all(k in atoms for k in ("N", "CA", "C")):
                ok = False
                break
            out = {k: atoms[k] for k in ("N", "CA", "C", "O") if k in atoms}
            if aa != "G":
                out["CB"] = virtual_cb(atoms["N"], atoms["CA"], atoms["C"])
            bnd_res.append((THREE.get(aa, "ALA"), out))
        if not ok:
            skip("binder residue missing N/CA/C")
            continue

        out_pdb = os.path.join(args.outdir, d + ".pdb")
        write_pdb(out_pdb, [(args.target_chain, tgt_res), (args.binder_chain, bnd_res)])
        bad = verify_pdb(out_pdb, {args.target_chain: len(tgt_res),
                                   args.binder_chain: len(bnd_res)})
        if bad:
            os.remove(out_pdb)
            skip(bad)
            continue
        made += 1

    print(f"make_initial_guess: wrote {made} guesses to {args.outdir}", file=sys.stderr)
    if skipped:
        print(f"  skipped: {skipped}", file=sys.stderr)
    if not made:
        sys.exit("make_initial_guess: produced NOTHING — refusing to report success")


if __name__ == "__main__":
    main()
