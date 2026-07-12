#!/usr/bin/env python3
"""ColabFold I/O glue: prep input FASTAs, parse outputs into metrics.json.

Subcommands:
  prep-monomer  : gather ProteinMPNN designs (temp_*/seqs/*.fa), SKIP the first record per
                  file (the poly-glycine RFdiffusion placeholder), write one FASTA of binder
                  monomers with provenance IDs  bb_<i>__T<temp>_s<sample>.
  parse-monomer : read colabfold monomer outputs + the prepped FASTA -> metrics.json with
                  {design, plddt_monomer, sequence} (sequence is threaded downstream).
  prep-complex  : from monomer-gate survivors (which carry their sequence), build multimer
                  FASTAs  target_seq:binder_seq  per survivor (ColabFold ':' chain delimiter).
  parse-complex : read colabfold complex outputs -> metrics.json with
                  {design, plddt_complex, iptm, ptm}.
"""
import argparse, glob, json, os, re

THREE2ONE = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
             'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
             'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_]", "", s.replace(".", "p"))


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


def chain_seq(pdb, chain):
    seen, seq = set(), []
    for ln in open(pdb):
        if ln.startswith(("ATOM", "HETATM")) and ln[21] == chain:
            k = ln[22:27]
            if k not in seen:
                seen.add(k); seq.append(THREE2ONE.get(ln[17:20].strip(), ""))
    return "".join(seq)


def _design_id(stem, header):
    """bb_0_T0p12_s1 from filename stem + a '>T=0.12, sample=1, ...' header (single '_')."""
    t = re.search(r"T=([0-9.]+)", header)
    s = re.search(r"sample=(\d+)", header)
    tag = []
    if t: tag.append("T" + t.group(1))
    if s: tag.append("s" + s.group(1))
    return _safe(stem + ("_" + "_".join(tag) if tag else "_" + header.split(",")[0]))


def prep_monomer(indir, out):
    files = sorted(glob.glob(os.path.join(indir, "temp_*", "seqs", "*.fa")) +
                   glob.glob(os.path.join(indir, "temp_*", "seqs", "*.fasta")))
    if not files:
        files = sorted(glob.glob(os.path.join(indir, "*.fa")) +
                       glob.glob(os.path.join(indir, "*.fasta")))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n = 0
    with open(out, "w") as fh:
        for f in files:
            stem = os.path.splitext(os.path.basename(f))[0]
            recs = read_fasta(f)
            for hdr, seq in recs[1:]:               # SKIP first (poly-G placeholder)
                if not seq:
                    continue
                fh.write(f">{_design_id(stem, hdr)}\n{seq}\n")
                n += 1
    print(f"prep-monomer: wrote {n} binder sequences (skipped {len(files)} placeholders) -> {out}")


def _score_json(indir, design):
    """The rank_001 (best) scores file for a design — NOT the PAE file (which has no plddt)."""
    c = sorted(glob.glob(os.path.join(indir, f"{design}_scores_rank_001_*.json")))
    if not c:
        c = sorted(glob.glob(os.path.join(indir, f"{design}_scores_rank_*.json")))  # rank_001 first
    return c[0] if c else None


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(sum(xs) / len(xs), 2) if xs else None


def _parse_log(indir):
    """ColabFold log.txt -> {design: {plddt, ptm[, iptm]}} from the reranked rank_001 line.

    Robust source of truth: colabfold reranks by pLDDT and logs e.g.
      'rank_001_alphafold2_ptm_model_5_seed_000 pLDDT=92.2 pTM=0.73 [ipTM=0.55]'
    under the preceding 'Query N/M: <design>' line.
    """
    out, cur = {}, None
    log = os.path.join(indir, "log.txt")
    if not os.path.exists(log):
        return out
    for ln in open(log):
        q = re.search(r"Query\s+\d+/\d+:\s+(\S+)", ln)
        if q:
            cur = q.group(1)
            continue
        r = re.search(r"rank_001_\S+\s+pLDDT=([\d.]+)\s+pTM=([\d.]+)(?:\s+ipTM=([\d.]+))?", ln)
        if r and cur:
            out[cur] = {"plddt": float(r.group(1)), "ptm": float(r.group(2))}
            if r.group(3):
                out[cur]["iptm"] = float(r.group(3))
            cur = None
    return out


def _from_json(indir, design):
    j = _score_json(indir, design)
    if not j:
        return {}
    try:
        d = json.load(open(j))
        out = {"plddt": _mean(d.get("plddt", []))}
        if isinstance(d.get("ptm"), (int, float)):
            out["ptm"] = round(d["ptm"], 4)
        if isinstance(d.get("iptm"), (int, float)):
            out["iptm"] = round(d["iptm"], 4)
        return out
    except Exception as e:
        return {"parse_error": str(e)}


def parse_monomer(indir, fasta, out):
    seqs = {h.split()[0]: s for h, s in read_fasta(fasta)}
    logd = _parse_log(indir)
    recs = []
    for design, seq in seqs.items():
        s = logd.get(design) or _from_json(indir, design)     # log first, JSON fallback
        recs.append({"design": design, "sequence": seq,
                     "plddt_monomer": s.get("plddt"), "ptm_monomer": s.get("ptm")})
    json.dump(recs, open(out, "w"), indent=2)
    print(f"parse-monomer: {len(recs)} designs -> {out}")


def prep_complex(survivors, out, target_seq=None, target_fasta=None,
                 target_pdb=None, target_chain="A"):
    if target_seq:
        tseq = target_seq
    elif target_fasta:
        tseq = read_fasta(target_fasta)[0][1]
    elif target_pdb:
        tseq = chain_seq(target_pdb, target_chain)
    else:
        raise SystemExit("prep-complex: need --target-seq, --target-fasta, or --target-pdb")
    surv = json.load(open(survivors))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n = 0
    with open(out, "w") as fh:
        for r in surv:
            bseq = r.get("sequence")
            if not bseq:
                continue
            fh.write(f">{r['design']}\n{tseq}:{bseq}\n")     # ':' = chain break (target:binder)
            n += 1
    print(f"prep-complex: built {n} target:binder multimer records -> {out}")


def parse_complex(indir, out):
    logd = _parse_log(indir)
    designs = set(logd) | {re.sub(r"_scores_rank_.*$", "", os.path.basename(j))
                           for j in glob.glob(os.path.join(indir, "*_scores_rank_*.json"))}
    recs = []
    for design in sorted(designs):
        s = logd.get(design) or _from_json(indir, design)
        recs.append({"design": design, "plddt_complex": s.get("plddt"),
                     "iptm": s.get("iptm"), "ptm": s.get("ptm")})
    json.dump(recs, open(out, "w"), indent=2)
    print(f"parse-complex: {len(recs)} designs -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep-monomer"); a.add_argument("--indir"); a.add_argument("--out")
    a = sub.add_parser("parse-monomer"); a.add_argument("--indir"); a.add_argument("--fasta"); a.add_argument("--out")
    a = sub.add_parser("prep-complex"); a.add_argument("--survivors"); a.add_argument("--out")
    a.add_argument("--target-seq"); a.add_argument("--target-fasta")
    a.add_argument("--target-pdb"); a.add_argument("--target-chain", default="A")
    a = sub.add_parser("parse-complex"); a.add_argument("--indir"); a.add_argument("--out")
    n = ap.parse_args()
    if n.cmd == "prep-monomer": prep_monomer(n.indir, n.out)
    elif n.cmd == "parse-monomer": parse_monomer(n.indir, n.fasta, n.out)
    elif n.cmd == "prep-complex": prep_complex(n.survivors, n.out, n.target_seq, n.target_fasta,
                                               n.target_pdb, n.target_chain)
    elif n.cmd == "parse-complex": parse_complex(n.indir, n.out)
