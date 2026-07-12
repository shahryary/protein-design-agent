#!/usr/bin/env python3
"""Build Boltz input FASTAs for the surviving complexes.

Boltz takes FASTA/YAML, not PDB. We read the target:binder sequences from the ColabFold
`complex_input.fasta` (one '>design' record per design), keep only designs that survived the
complex gate, and write one Boltz FASTA per design with two protein chains (A=target,
B=binder). Survivor ids are normalised (the rank/model/seed suffix on a prediction filename
is stripped) so e.g. bb_1_T0p12_s1_unrelaxed_rank_001_..._seed_000 -> bb_1_T0p12_s1.
"""
import argparse, glob, json, os, re


def read_fasta(path):
    recs, hdr, seq = [], None, []
    for ln in open(path):
        ln = ln.rstrip("\n")
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(seq)))
            hdr, seq = ln[1:], []
        elif ln:
            seq.append(ln.strip())
    if hdr is not None:
        recs.append((hdr, "".join(seq)))
    return recs


def _clean(design):
    return re.sub(r"_(unrelaxed|relaxed)?_?rank_\d.*$", "", re.sub(r"_scores_rank_.*$", "", design))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--survivors", required=True)        # complex_gate metrics.json
    ap.add_argument("--complex-fasta", required=True)    # predict_complex/complex_input.fasta
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--msa", default="empty")            # Boltz MSA field (empty = single-seq)
    a = ap.parse_args()

    seqs = {h.split()[0]: s for h, s in read_fasta(a.complex_fasta)}
    surv = json.load(open(a.survivors)) if os.path.exists(a.survivors) else []
    want = []
    seen = set()
    for r in surv:
        d = _clean(r.get("design", ""))
        if d and d in seqs and d not in seen:
            seen.add(d); want.append(d)
    if not want:                                         # fallback: all designs in the fasta
        want = list(seqs)

    os.makedirs(a.outdir, exist_ok=True)
    n = 0
    for d in want:
        cx = seqs[d]
        if ":" not in cx:
            continue
        target, binder = cx.split(":", 1)
        with open(os.path.join(a.outdir, f"{d}.fasta"), "w") as fh:
            fh.write(f">A|protein|{a.msa}\n{target}\n>B|protein|{a.msa}\n{binder}\n")
        n += 1
    print(f"boltz_prep: wrote {n} Boltz FASTAs -> {a.outdir}")


if __name__ == "__main__":
    main()
