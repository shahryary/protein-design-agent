#!/usr/bin/env python3
"""Summarize cross-chain predicted aligned error over a set of prediction files."""
from __future__ import annotations
import argparse, csv, glob, json, os, re, sys
import numpy as np


def chain_lens(pdb):
    n = {}
    for l in open(pdb):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            n[l[21]] = n.get(l[21], 0) + 1
    return n


def pae_interaction(pae_json, pdb, target="A", binder="B"):
    """Mean cross-chain PAE between the BINDER and ALL target chains.

    MULTI-CHAIN AWARE. `target` may name several chains ("AB"), and with a composite epitope it
    must: TNF-alpha's receptor site spans two protomers, so the predicted complex is
    target1:target2:binder. The single-chain version compared the PAE matrix against la+lb
    (304) when it is actually 423x423, failed the shape check and returned None for EVERY
    design - "0 scored", which reads exactly like "no predictions yet".

    Chain order follows the PDB, and the PAE matrix is in that same order, so the binder's block
    is located by walking the chains rather than assumed to be last.
    """
    d = json.load(open(pae_json))
    P = d.get("pae") or d.get("predicted_aligned_error")
    if P is None:
        return None, "no pae key"
    P = np.asarray(P, dtype=np.float32)
    n = chain_lens(pdb)                       # ordered: insertion order == PDB order == PAE order
    tchains = [c for c in str(target) if c.strip()] or ["A"]
    missing = [c for c in tchains + [binder] if c not in n]
    if missing:
        return None, f"chains {missing} absent; file has {list(n)}"
    # Every chain in the file must be accounted for. Otherwise a 3-chain complex scored with the
    # single-chain defaults (target="A", binder="B") silently returns PROTOMER A vs PROTOMER B --
    # a plausible number that has nothing to do with the binder. Refuse instead of guessing.
    unclaimed = [c for c in n if c not in set(tchains) | {binder}]
    if unclaimed:
        return None, (f"chains {unclaimed} are neither target {tchains} nor binder {binder!r}; "
                      f"pass --target-chain/--binder-chain covering all of {list(n)}")
    total = sum(n.values())
    if P.ndim != 2 or P.shape[0] != total:
        return None, f"pae {P.shape} vs total L {total} over chains {dict(n)}"
    # column span of each chain, in PDB order
    off, span = 0, {}
    for c, L in n.items():
        span[c] = (off, off + L); off += L
    bs, be = span[binder]
    ti = np.concatenate([np.arange(*span[c]) for c in tchains])
    bi = np.arange(bs, be)
    # BOTH blocks: PAE is asymmetric -- PAE[i][j] is the error in j's position when aligned on i.
    tb = P[np.ix_(ti, bi)].mean()
    bt = P[np.ix_(bi, ti)].mean()
    return float((tb + bt) / 2), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir containing <shard>/predict_complex/<member>/")
    ap.add_argument("--glob", default="*/predict_complex/*",
                    help="pattern under --run locating each prediction dir")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--threshold", type=float, default=10.0, help="Bennett ~10 A")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dirs = sorted(d for d in glob.glob(os.path.join(a.run, a.glob)) if os.path.isdir(d))
    if not dirs:
        sys.exit(f"pae_interaction_batch: nothing matched {a.run}/{a.glob}")
    print(f"{len(dirs)} prediction dirs")

    res, errs = {}, {}
    for k, d in enumerate(dirs, 1):
        member = os.path.basename(d)
        for pdb in glob.glob(os.path.join(d, "*rank_001*.pdb")):
            name = re.sub(r"_unrelaxed_rank.*$", "", os.path.basename(pdb))
            pj = glob.glob(os.path.join(d, f"{name}_predicted_aligned_error*.json"))
            if not pj:
                errs[(name, member)] = "no pae json"
                continue
            v, e = pae_interaction(pj[0], pdb, a.target_chain, a.binder_chain)
            if v is None:
                errs[(name, member)] = e
            else:
                res.setdefault(name, {})[member] = v
        print(f"  [{k}/{len(dirs)}] {d.split('/')[-3]}/{member}: {len(res)} scored", flush=True)

    members = sorted({m for v in res.values() for m in v})
    with open(a.out, "w", newline="") as w:
        wr = csv.writer(w)
        wr.writerow(["name"] + [f"pae_interaction_{m}" for m in members] + ["pae_worst"])
        for n in sorted(res):
            vals = [res[n].get(m) for m in members]
            worst = max([v for v in vals if v is not None], default="")
            wr.writerow([n] + ["" if v is None else round(v, 2) for v in vals] +
                        ["" if worst == "" else round(worst, 2)])
    print(f"\nwrote {a.out}  ({len(res)} designs, {len(errs)} errors)")

    for m in members:
        V = [v[m] for v in res.values() if m in v]
        if V:
            print(f"  [{m}] median {np.median(V):.2f}  min {min(V):.2f}  "
                  f"< {a.threshold}: {sum(1 for x in V if x < a.threshold)}/{len(V)}  "
                  f"< 15: {sum(1 for x in V if x < 15)}")
    both = {n: v for n, v in res.items() if all(m in v for m in members)}
    passing = sorted((n for n, v in both.items() if all(v[m] < a.threshold for m in members)),
                     key=lambda n: max(both[n].values()))
    print(f"\n  *** below {a.threshold} A on ALL members: {len(passing)}/{len(both)} ***")
    for n in passing[:25]:
        print(f"      {n:<30} " + "  ".join(f"{m} {both[n][m]:.2f}" for m in members))
    if errs:
        ex = list(errs.items())[:3]
        print(f"\n  errors ({len(errs)}), e.g. {ex}")


if __name__ == "__main__":
    main()
