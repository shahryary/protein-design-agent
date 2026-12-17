#!/usr/bin/env python3
"""Build AF3-style OpenDDE JSON from a target sequence plus a design table.

OpenDDE takes neither FASTA nor PDB. Each job is one complex; each chain is one entity with its
own `count`, so a homo-oligomer is `count: N` on a single entity rather than N repeated entries.
"""
from __future__ import annotations
import argparse, csv, json, os


def single_seq_a3m(name: str, seq: str, outdir: str) -> str:
    """Write a ONE-ROW a3m: the chain's own sequence and nothing else.

    Missing alignment paths may trigger a remote search in the external tool.
    """
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f"{name}.a3m")
    with open(p, "w") as w:
        w.write(f">{name}\n{seq}\n")
    return os.path.abspath(p)


def chain(seq: str, count: int = 1, msa: str | None = None) -> dict:
    """One entity. `msa` sets `unpairedMsaPath`, the field OpenDDE reads for a precomputed a3m.

    """
    c = {"proteinChain": {"count": count, "sequence": seq, "modifications": []}}
    if msa:
        c["proteinChain"]["unpairedMsaPath"] = os.path.abspath(msa)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="target sequence, or a path to a 1-record fasta")
    ap.add_argument("--target-count", type=int, default=1,
                    help="copies of the target: a homotrimer is count=3, not three entities")
    ap.add_argument("--designs", required=True, help="csv with columns name,sequence")
    ap.add_argument("--name-col", default="design")
    ap.add_argument("--seq-col", default="sequence")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-msa", default=None,
                    help="a3m for the TARGET chain (sets unpairedMsaPath). Generate it with the "
                         "LOCAL colabfold_search -- see skills/colabfold target_msa.")
    ap.add_argument("--binder-msa-dir", default=None,
                    help="write a one-row a3m per design here and point the binder chain at it. "
                         "Required to keep the job local whenever --target-msa is used: a chain "
                         "with no MSA path makes OpenDDE search the PUBLIC ColabFold API for the "
                         "entire job. Defaults to <out dir>/binder_msa.")
    ap.add_argument("--chunk", type=int, default=0,
                    help="split into files of N jobs (0 = one file)")
    a = ap.parse_args()

    tgt = a.target
    if os.path.exists(tgt):
        body = [l.strip() for l in open(tgt) if l.strip() and not l.startswith(">")]
        tgt = "".join(body)
    if a.target_msa and not os.path.exists(a.target_msa):
        raise SystemExit(f"--target-msa {a.target_msa} does not exist")
    if not tgt or not tgt.isalpha():
        raise SystemExit(f"target sequence looks wrong ({tgt[:40]!r}) -- expected amino acids")

    jobs = []
    with open(a.designs) as fh:
        for r in csv.DictReader(fh):
            nm, sq = r.get(a.name_col), r.get(a.seq_col)
            if not nm or not sq:
                raise SystemExit(f"row missing {a.name_col!r}/{a.seq_col!r}: {r}")
            bmsa = None
            if a.target_msa:
                # The target has an alignment, so the binder MUST carry an explicit empty one or
                # the whole job goes out to api.colabfold.com. See single_seq_a3m().
                bdir = a.binder_msa_dir or os.path.join(
                    os.path.dirname(os.path.abspath(a.out)) or ".", "binder_msa")
                bmsa = single_seq_a3m(nm, sq, bdir)
            jobs.append({"name": nm, "covalent_bonds": [],
                         "sequences": [chain(tgt, a.target_count, msa=a.target_msa),
                                       chain(sq, msa=bmsa)]})
    if not jobs:
        raise SystemExit("no designs read -- check --name-col/--seq-col")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.chunk and a.chunk > 0:
        base, ext = os.path.splitext(a.out)
        n = 0
        for i in range(0, len(jobs), a.chunk):
            p = f"{base}_{i // a.chunk:03d}{ext or '.json'}"
            json.dump(jobs[i:i + a.chunk], open(p, "w"), indent=1); n += 1
        print(f"  wrote {n} files of <= {a.chunk} jobs ({len(jobs)} total), target {len(tgt)} aa")
    else:
        json.dump(jobs, open(a.out, "w"), indent=1)
        print(f"  wrote {a.out}: {len(jobs)} jobs, target {len(tgt)} aa x{a.target_count}")
        if a.target_msa:
            print(f"  target MSA  {a.target_msa}")
            print(f"  binder MSA  one-row a3m per design -> NO external MSA search for any chain")


if __name__ == "__main__":
    main()
