#!/usr/bin/env python3
"""Write per-structure position constraints from backbone geometry."""

import argparse, json, os, sys, csv
import numpy as np

ALPHABET = "ACDEFGHIKLMNPQRSTVWXYZ"[:21]   # ProteinMPNN's 21-letter alphabet order
CARBOX_ATOMS = {"OE1", "OE2", "OD1", "OD2"}


def parse_pdb(path):
    """-> {chain: {resnum: {atom: np.array([x,y,z])}}}, preserving residue order."""
    chains, order = {}, {}
    with open(path) as fh:
        for ln in fh:
            if not ln.startswith("ATOM"):
                continue
            atom = ln[12:16].strip()
            ch = ln[21]
            resnum = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            chains.setdefault(ch, {}).setdefault(resnum, {})[atom] = xyz
            order.setdefault(ch, [])
            if resnum not in order[ch]:
                order[ch].append(resnum)
    return chains, order


def kabsch(mob, ref):
    """Rigid transform taking `mob` onto `ref` (both (N,3)). -> (R, t, rmsd).

    Needed because RFdiffusion RECENTERS AND REORIENTS its output: the target in a backbone
    file is the same structure in a different frame (measured ~70 A CA RMSD to the input).
    So side-chain coordinates from the original target must be superimposed onto each
    backbone's frame before any distance to the binder means anything.
    """
    cm, cr = mob.mean(0), ref.mean(0)
    P, Q = mob - cm, ref - cr
    V, S, Wt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    R = V @ D @ Wt                      # apply as  x @ R
    t = cr - cm @ R
    rmsd = float(np.sqrt(np.mean(np.sum((mob @ R + t - ref) ** 2, axis=1))))
    return R, t, rmsd


def virtual_cb(n, ca, c):
    """Standard virtual-CB construction from backbone N, CA, C.

    NOTE the last term is `cc` (the C-CA *vector*), not `c` (the absolute C coordinate).
    Using `c` was a real bug here on 2026-09-30: it put the virtual CB a median of 27 A from
    its own CA instead of 1.53 A, which silently invalidated every reach/direction test in
    this script. Guarded by self_test() below and tests/test_virtual_cb.py.
    """
    b, cc = ca - n, c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def self_test(pdb, chain="A", tol=0.35):
    """Validate virtual_cb against residues that have a REAL CB in `pdb`.

    Cheap (pure geometry on a file we already read) and it catches the class of error that
    is otherwise invisible: a wrong CB still yields plausible-looking distances and a
    confident, meaningless list of switch positions.
    """
    at = parse_pdb(pdb)[0].get(chain, {})
    errs = []
    for a in at.values():
        if {"N", "CA", "C", "CB"} <= set(a):
            errs.append(float(np.linalg.norm(virtual_cb(a["N"], a["CA"], a["C"]) - a["CB"])))
    if not errs:
        return None                      # no side chains to check against
    med = float(np.median(errs))
    if med > tol:
        raise SystemExit(
            f"virtual_cb self-test FAILED on {os.path.basename(pdb)}: median error {med:.2f} A "
            f"over {len(errs)} residues (tolerance {tol}). Refusing to place histidines from "
            f"broken geometry.")
    return med, len(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", required=True, help="dir of RFdiffusion backbone PDBs")
    ap.add_argument("--target-pdb", required=True,
                    help="the ORIGINAL target PDB, with side chains. Required because "
                         "RFdiffusion writes backbone-only output (N/CA/C/O) for EVERY "
                         "chain, so the carboxylate oxygens do not exist in the backbone "
                         "files. Safe to take them from here: the target is held fixed "
                         "during diffusion (observed motif RMSD 0.12 A), and the frame is "
                         "verified per backbone below.")
    ap.add_argument("--max-frame-rmsd", type=float, default=1.0,
                    help="fail if target CA positions disagree between the backbone and "
                         "--target-pdb by more than this; catches a renumbered or "
                         "re-oriented target instead of silently scoring wrong geometry")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--carboxylates", required=True,
                    help="comma-separated TARGET residue numbers, PDB numbering as in the file")
    ap.add_argument("--n-his", type=int, default=3, help="max His to place per backbone")
    ap.add_argument("--dmin", type=float, default=3.5)
    ap.add_argument("--dmax", type=float, default=7.0)
    ap.add_argument("--min-cos", type=float, default=0.30)
    ap.add_argument("--burial-radius", type=float, default=10.0)
    ap.add_argument("--max-target-neighbors", type=int, default=99,
                    help="reject a position with more than this many TARGET CA atoms within "
                         "--burial-radius of the virtual CB. Default 99 = off, preserving the "
                         "old behaviour; 5 is the data-supported value (see the note in the "
                         "selection loop). This is burial BY THE TARGET on binding, which "
                         "--max-neighbors does not capture.")
    ap.add_argument("--max-neighbors", type=int, default=16,
                    help="reject positions more buried than this (CA count within radius)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    want = [int(x) for x in args.carboxylates.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)
    pdbs = sorted(f for f in os.listdir(args.backbones) if f.endswith(".pdb"))
    if not pdbs:
        sys.exit(f"no .pdb files in {args.backbones}")

    # --- carboxylate oxygens come from the ORIGINAL target, which has side chains ---
    tchains, _ = parse_pdb(args.target_pdb)
    torig = tchains.get(args.target_chain, {})
    if not torig:
        sys.exit(f"--target-pdb has no chain {args.target_chain}")
    carbox = {}
    for rn in want:
        oxys = [v for k, v in torig.get(rn, {}).items() if k in CARBOX_ATOMS]
        if oxys:
            carbox[rn] = oxys
    missing = [rn for rn in want if rn not in carbox]
    if missing:
        sys.exit(f"--carboxylates {missing} carry no OE*/OD* atoms in {args.target_pdb} "
                 f"chain {args.target_chain}. Check the residue numbering.")
    st = self_test(args.target_pdb, args.target_chain)
    if st:
        print(f"virtual_cb self-test: median error {st[0]:.3f} A over {st[1]} residues")
    print(f"carboxylate oxygens from {os.path.basename(args.target_pdb)}: " +
          ", ".join(f"{rn}({len(v)}O)" for rn, v in sorted(carbox.items())))

    omit, rows, no_site, frame_rmsds = {}, [], [], []
    for fn in pdbs:
        name = os.path.splitext(fn)[0]
        chains, order = parse_pdb(os.path.join(args.backbones, fn))
        tgt = chains.get(args.target_chain, {})
        bnd = chains.get(args.binder_chain, {})
        if not tgt or not bnd:
            no_site.append((name, "missing chain"))
            continue

        # Frame check: the backbone's target CAs must sit where the original's do, or the
        # carboxylate coordinates we are about to use belong to a different frame.
        shared = [rn for rn in tgt if rn in torig
                  and "CA" in tgt[rn] and "CA" in torig[rn]]
        if len(shared) < 10:
            sys.exit(f"{name}: only {len(shared)} target residues shared with "
                     f"--target-pdb — numbering does not line up, refusing to guess.")
        shared.sort()
        R, t, fit = kabsch(np.array([torig[rn]["CA"] for rn in shared]),
                           np.array([tgt[rn]["CA"] for rn in shared]))
        if fit > args.max_frame_rmsd:
            sys.exit(f"{name}: target CA RMSD is still {fit:.2f} A AFTER superposition "
                     f"(> {args.max_frame_rmsd}) over {len(shared)} residues. The backbone's "
                     f"target is not the same structure as --target-pdb — refusing to guess.")
        # carboxylate oxygens moved into THIS backbone's frame
        carbox_here = {rn: [o @ R + t for o in oxys] for rn, oxys in carbox.items()}
        frame_rmsds.append(fit)

        # binder virtual CB + burial
        resnums = order[args.binder_chain]
        cb, ca_all = {}, {}
        for i, rn in enumerate(resnums, start=1):      # i is 1-based chain index for MPNN
            a = bnd[rn]
            if not {"N", "CA", "C"} <= set(a):
                continue
            cb[i] = virtual_cb(a["N"], a["CA"], a["C"])
            ca_all[i] = a["CA"]
        ca_arr = np.array(list(ca_all.values()))
        # TARGET CA atoms in this backbone's frame, for the complex-burial test below.
        tgt_ca_arr = np.array([a["CA"] for a in tgt.values() if "CA" in a])

        cands = []
        for i, cbi in cb.items():
            nb = int((np.linalg.norm(ca_arr - cbi, axis=1) <= args.burial_radius).sum()) - 1
            if nb > args.max_neighbors:
                continue                                # too buried: pKa would drop below 6
            # Count target contacts separately from binder contacts.
            ntgt = (int((np.linalg.norm(tgt_ca_arr - cbi, axis=1) <= args.burial_radius).sum())
                    if len(tgt_ca_arr) else 0)
            if ntgt > args.max_target_neighbors:
                continue
            u_cb = cbi - ca_all[i]
            n_cb = np.linalg.norm(u_cb)
            if n_cb < 1e-6:
                continue
            u_cb = u_cb / n_cb
            for rn, oxys in carbox_here.items():
                for o in oxys:
                    d = float(np.linalg.norm(cbi - o))
                    if not (args.dmin <= d <= args.dmax):
                        continue
                    v = o - ca_all[i]
                    nv = np.linalg.norm(v)
                    if nv < 1e-6:
                        continue
                    cos = float(np.dot(u_cb, v / nv))
                    if cos < args.min_cos:
                        continue
                    score = (cos * (1.0 - abs(d - 5.7) / 4.0)
                             * (1.0 - nb / 40.0) * (1.0 - ntgt / 20.0))
                    cands.append(dict(pos=i, partner=rn, dist=d, cos=cos,
                                      neighbors=nb, target_neighbors=ntgt, score=score))

        if not cands:
            no_site.append((name, "no position reaches a carboxylate"))
            omit[name] = {args.target_chain: [], args.binder_chain: []}
            continue

        # greedy: best score first, one His per position, prefer a NEW carboxylate
        cands.sort(key=lambda c: -c["score"])
        chosen, used_pos, used_partner = [], set(), set()
        for pool in (
            [c for c in cands if c["partner"] not in used_partner],   # pass 1: new partners
            cands,                                                   # pass 2: anything left
        ):
            for c in pool:
                if len(chosen) >= args.n_his:
                    break
                if c["pos"] in used_pos or (pool is not cands and c["partner"] in used_partner):
                    continue
                chosen.append(c)
                used_pos.add(c["pos"])
                used_partner.add(c["partner"])
            if len(chosen) >= args.n_his:
                break

        positions = sorted(c["pos"] for c in chosen)
        omit[name] = {
            args.target_chain: [],
            # omit every amino acid except H at these positions -> MPNN must choose His
            args.binder_chain: [[positions, "".join(a for a in "ACDEFGIKLMNPQRSTVWY")]],
        }
        for c in sorted(chosen, key=lambda c: c["pos"]):
            rows.append(dict(backbone=name, binder_pos=c["pos"], target_partner=c["partner"],
                             cb_to_O=round(c["dist"], 2), cos=round(c["cos"], 3),
                             neighbors=c["neighbors"], score=round(c["score"], 4),
                             n_his_this_bb=len(chosen)))

    jpath = os.path.join(args.out_dir, "omit_AA.jsonl")
    with open(jpath, "w") as fh:
        json.dump(omit, fh)
        fh.write("\n")
    tpath = os.path.join(args.out_dir, "his_switch.tsv")
    with open(tpath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["backbone", "binder_pos", "target_partner",
                                           "cb_to_O", "cos", "neighbors", "score",
                                           "n_his_this_bb"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    placed = len({r["backbone"] for r in rows})
    if frame_rmsds:
        print(f"target superposition : mean {np.mean(frame_rmsds):.3f} A, max "
              f"{max(frame_rmsds):.3f} A (RFdiffusion reorients output; the\n                       original target is Kabsch-fitted onto each backbone)")
    print(f"backbones            : {len(pdbs)}")
    print(f"with >=1 His site    : {placed}")
    print(f"with NO site         : {len(no_site)}")
    if rows:
        import collections
        per = collections.Counter(r["backbone"] for r in rows)
        dist = collections.Counter(per.values())
        print(f"His per backbone     : " +
              ", ".join(f"{k} His x{v}" for k, v in sorted(dist.items())))
        pc = collections.Counter(r["target_partner"] for r in rows)
        print(f"carboxylate usage    : " + ", ".join(f"{k}:{v}" for k, v in sorted(pc.items())))
        ds = [r["cb_to_O"] for r in rows]
        print(f"CB..O distance       : mean {np.mean(ds):.2f} A, range "
              f"{min(ds):.2f}-{max(ds):.2f}")
    if no_site[:3]:
        print("examples with no site:", ", ".join(f"{n} ({why})" for n, why in no_site[:3]))
    print(f"\nwrote {jpath}\n      {tpath}")
    if placed and placed < len(pdbs) * 0.2:
        print("\nWARNING: fewer than 20% of backbones can host a switch. Loosen --dmax or "
              "--min-cos, or the hotspots may not be pointing the binder at the "
              "carboxylates at all.")


if __name__ == "__main__":
    main()
