#!/usr/bin/env python3
"""A TWO-CHAIN target must reach the predicted complex intact.

TNF-alpha's receptor-binding site sits BETWEEN two protomers, so the epitope is composite and the
target is two chains. Before this was supported, `prep-complex` took a single `--target-chain A`
and emitted `targetA:binder` — the second protomer vanished silently, the binder would have been
folded against half of its epitope, and every downstream interface metric would have been measured
against a target that does not exist. Nothing would have errored.

Guards three things:
  1. prep-complex with `--target-chain AB` writes target1:target2:binder, in that order, with the
     binder LAST (everything downstream assumes that).
  2. complex-a3m gives EVERY chain its own MSA row block. A chain with no block gets an empty
     unpaired MSA and AF2 raises "MSA 0 must contain at least one sequence" — which colabfold
     catches per query, logs, and still exits 0 (see test_complex_a3m.py).
  3. a HETERO-oligomer target with one shared a3m is REFUSED rather than silently handed one
     chain the other chain's alignment.
"""
import json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
IO = os.path.join(HERE, "..", "skills", "colabfold", "colabfold_io.py")

TA = "MKTAYIAKQRQISFVKSHFSRQ"      # 22 aa, "protomer" sequence
TB = TA                             # homo-oligomer: identical
BIND = "GSHMLEEAKKLAEEAWKKLA"      # 20 aa binder


def _pdb(path, chains):
    """Minimal CA-only PDB with the given {chain: sequence}."""
    aa3 = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU",
           "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE",
           "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"}
    n = 0
    with open(path, "w") as fh:
        for ch, seq in chains.items():
            for i, c in enumerate(seq, start=1):
                n += 1
                fh.write(f"ATOM  {n:5d}  CA  {aa3[c]} {ch}{i:4d}    "
                         f"{i*3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n")
        fh.write("END\n")


def test_multichain_target():
    with tempfile.TemporaryDirectory() as d:
        pdb = os.path.join(d, "target.pdb")
        _pdb(pdb, {"A": TA, "B": TB})
        surv = os.path.join(d, "surv.json")
        json.dump([{"design": "bb_s0_1", "sequence": BIND},
                   {"design": "bb_s0_2", "sequence": BIND}], open(surv, "w"))
        fasta = os.path.join(d, "complex.fasta")

        # --- 1. prep-complex with a two-chain target
        subprocess.run([sys.executable, IO, "prep-complex", "--survivors", surv, "--out", fasta,
                        "--target-pdb", pdb, "--target-chain", "AB"], check=True,
                       stdout=subprocess.DEVNULL)
        body = [l.strip() for l in open(fasta) if not l.startswith(">") and l.strip()]
        assert body, "prep-complex wrote no records"
        for rec in body:
            parts = rec.split(":")
            assert len(parts) == 3, f"expected target:target:binder, got {len(parts)} chains"
            assert parts[0] == TA and parts[1] == TB, "target chains wrong or out of order"
            assert parts[2] == BIND, "binder must be the LAST chain"
        print(f"  ok  prep-complex emitted {len(body)} records of target:target:binder")

        # a single-chain target must still behave exactly as before
        f1 = os.path.join(d, "single.fasta")
        subprocess.run([sys.executable, IO, "prep-complex", "--survivors", surv, "--out", f1,
                        "--target-pdb", pdb, "--target-chain", "A"], check=True,
                       stdout=subprocess.DEVNULL)
        one = [l.strip() for l in open(f1) if not l.startswith(">") and l.strip()][0]
        assert len(one.split(":")) == 2, "single-chain target regressed"
        print("  ok  single-chain target still emits target:binder")

        # --- 2. complex-a3m gives every chain a block
        a3m_t = os.path.join(d, "target.a3m")
        open(a3m_t, "w").write(f">query\n{TA}\n>hit1\n{TA}\n>hit2\n{TA}\n")
        outdir = os.path.join(d, "a3m")
        r = subprocess.run([sys.executable, IO, "complex-a3m", "--fasta", fasta,
                            "--outdir", outdir, "--target-a3m", a3m_t],
                           capture_output=True, text=True)
        assert r.returncode == 0, f"complex-a3m failed: {r.stderr}"
        made = sorted(f for f in os.listdir(outdir) if f.endswith(".a3m"))
        assert made, "complex-a3m produced nothing"
        txt = open(os.path.join(outdir, made[0])).read().splitlines()
        assert txt[0].startswith("#"), "missing ColabFold '#L1,L2,L3' header"
        lens = [int(x) for x in txt[0][1:].split("\t")[0].split(",")]
        assert lens == [len(TA), len(TB), len(BIND)], f"header lengths wrong: {lens}"
        total = sum(lens)
        # every chain needs >=1 row whose residues fall in ITS column block
        blocks = [0, 0, 0]
        off = [0, lens[0], lens[0] + lens[1]]
        for line in txt[3:]:
            if line.startswith(">") or not line.strip():
                continue
            row = line.strip()
            if len(row) != total:
                continue
            for ci in range(3):
                seg = row[off[ci]:off[ci] + lens[ci]]
                others = row[:off[ci]] + row[off[ci] + lens[ci]:]
                if seg.strip("-") and not others.strip("-"):
                    blocks[ci] += 1
        assert all(b >= 1 for b in blocks), (
            f"chain(s) with NO MSA row of their own: {blocks}. AF2 raises 'MSA 0 must contain at "
            f"least one sequence' for such a chain, and colabfold still exits 0.")
        print(f"  ok  all 3 chains have their own MSA block (rows per chain: {blocks})")

        # --- 3. hetero-oligomer with one shared a3m must be REFUSED
        het = os.path.join(d, "het.fasta")
        open(het, "w").write(f">d1\n{TA}:{'W'*len(TA)}:{BIND}\n")
        r = subprocess.run([sys.executable, IO, "complex-a3m", "--fasta", het,
                            "--outdir", os.path.join(d, "a3m2"), "--target-a3m", a3m_t],
                           capture_output=True, text=True)
        assert r.returncode != 0, "hetero-oligomer target was silently accepted with one a3m"
        assert "DIFFERENT sequences" in (r.stdout + r.stderr), "refusal did not explain why"
        print("  ok  hetero-oligomer target with a single a3m is refused")

    print("test_multichain_target: PASS")


if __name__ == "__main__":
    test_multichain_target()
