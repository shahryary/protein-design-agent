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


def chain_seq(pdb, chain, region=None):
    """Sequence of `chain`, optionally restricted to a "lo-hi" residue-number range.

    Set a region when the input contains additional domains.
    """
    lo = hi = None
    if region:
        lo, hi = (int(x) for x in str(region).split("-"))
    seen, seq = set(), []
    for ln in open(pdb):
        if ln.startswith(("ATOM", "HETATM")) and ln[21] == chain:
            k = ln[22:27]
            if k in seen:
                continue
            if lo is not None:
                try:
                    rn = int(ln[22:26])
                except ValueError:
                    continue
                if not (lo <= rn <= hi):
                    continue
            seen.add(k)
            seq.append(THREE2ONE.get(ln[17:20].strip(), ""))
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
                 target_pdb=None, target_chain="A", target_region=None, seq_source=None):
    # `target_chain` MAY NAME SEVERAL CHAINS, e.g. "AB". A composite epitope that spans two
    # protomers (TNF-alpha's receptor site sits between subunits) needs every one of them in the
    # predicted complex: with only chain A the binder would be folded against half its epitope,
    # and the resulting interface metrics would be measured against a target that does not exist.
    # Each chain becomes its own ':'-separated record, so the output is target1:target2:...:binder.
    chains = [c for c in str(target_chain) if c.strip()] or ["A"]
    if target_seq:
        tseqs = str(target_seq).split(":")
    elif target_fasta:
        tseqs = read_fasta(target_fasta)[0][1].split(":")
    elif target_pdb:
        tseqs = [chain_seq(target_pdb, c, target_region) for c in chains]
    else:
        raise SystemExit("prep-complex: need --target-seq, --target-fasta, or --target-pdb")
    if any(not s for s in tseqs):
        raise SystemExit(f"prep-complex: empty sequence for one of chains {chains} in "
                         f"{target_pdb} over region {target_region}")
    surv = json.load(open(survivors))
    # A second-stage refold reads its survivors from a GATE, and gate rows do not carry the
    # binder sequence: `parse_complex` records hold design/plddt_complex/iptm/ptm, and
    # `panel_gate` merges those per member. Only the monomer side (`parse_monomer`) keeps
    # `sequence`. So allow a lookup by design id against an earlier step's metrics.json.
    lookup = {}
    if seq_source and os.path.exists(seq_source):
        lookup = {r["design"]: r["sequence"] for r in json.load(open(seq_source))
                  if r.get("design") and r.get("sequence")}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n, missing = 0, []
    with open(out, "w") as fh:
        for r in surv:
            bseq = r.get("sequence") or lookup.get(r.get("design"))
            if not bseq:
                missing.append(r.get("design", "?"))
                continue
            # ':' = chain break. One record per target chain, then the binder last.
            fh.write(">" + r["design"] + "\n" + ":".join(tseqs + [bseq]) + "\n")
            n += 1
    if not n:
        raise SystemExit(
            f"prep-complex: built 0 records from {len(surv)} survivors -- every one lacked a\n"
            f"  binder sequence, and {'the --seq-source lookup did not cover them' if lookup else 'no --seq-source was given'}.\n"
            f"  Gate rows (panel_gate / parse-complex) do NOT carry `sequence`; only\n"
            f"  parse-monomer output does. Pass --seq-source <run>/<monomer step>/metrics.json.\n"
            f"  Refusing to write an empty fasta, which would make colabfold fold nothing and\n"
            f"  still exit 0.")
    if missing:
        print(f"prep-complex: WARNING {len(missing)} survivors had no sequence "
              f"(e.g. {missing[:3]}) and were dropped")
    print(f"prep-complex: built {n} multimer records ({len(tseqs)} target chain(s) + binder) -> {out}")


def target_csv(pdb, chain, out, ident, region=None):
    """Append `id,sequence` for one panel member's target chain to a colabfold_search CSV."""
    seq = chain_seq(pdb, chain, region)
    if not seq:
        raise SystemExit(f"target-csv: empty sequence for {pdb} chain {chain} region {region}")
    with open(out, "a") as fh:
        fh.write(f"{ident},{seq}\n")
    print(f"target-csv: {ident} = {len(seq)} aa (region {region or 'full chain'}) -> {out}")


def _read_a3m(path):
    recs, name, seq = [], None, []
    for ln in open(path):
        ln = ln.rstrip("\n")
        if ln.startswith(">"):
            if name is not None:
                recs.append((name, "".join(seq)))
            name, seq = ln[1:], []
        elif ln:
            seq.append(ln.strip())
    if name is not None:
        recs.append((name, "".join(seq)))
    return recs


def complex_a3m(fasta, outdir, target_a3m=None, binder_a3m=None):
    """One ColabFold complex .a3m per design, giving the TARGET an alignment and the binder none.

    Format is ColabFold's unpaired ("block-diagonal") complex a3m:
        #L1,L2<TAB>1,1
        >101<TAB>102
        <concatenated query>
        then, per chain, its MSA rows padded with '-' over the other chains' columns.
    """
    os.makedirs(outdir, exist_ok=True)
    n = 0
    _noted = False
    for design, seq in read_fasta(fasta):
        chains = seq.split(":")
        lens = [len(c) for c in chains]
        # THE BINDER IS ALWAYS THE LAST CHAIN; everything before it is target. With a composite
        # epitope the target is several chains (TNF-alpha's receptor site spans two protomers),
        # and each needs its own MSA row block or AF2 folds that chain from a single sequence.
        # For a HOMO-oligomer every target chain has the same sequence, so one a3m serves them
        # all -- which is the TNF case. If that ever stops being true (a hetero-oligomer target),
        # this silently gives the second chain the first chain's alignment, so the assumption is
        # asserted rather than assumed.
        n_target = len(chains) - 1
        per_chain = [target_a3m] * n_target + [binder_a3m]
        if n_target > 1:
            if len(set(chains[:n_target])) != 1:
                raise SystemExit(
                    f"complex-a3m: {design} has {n_target} target chains with DIFFERENT sequences, "
                    f"but only one --target-a3m was given. Reusing it would hand one chain the "
                    f"other's alignment. Pass a per-chain a3m for a hetero-oligomer target.")
            if not _noted:
                print(f"complex-a3m: {n_target} identical target chains (homo-oligomer); "
                      f"reusing the one target MSA for each")
                _noted = True
        lines = ["#" + ",".join(str(l) for l in lens) + "\t" + ",".join("1" for _ in chains),
                 ">" + "\t".join(str(101 + i) for i in range(len(chains))),
                 "".join(chains)]
        for ci in range(len(chains)):
            a3m = per_chain[ci] if ci < len(per_chain) else None
            left, right = "-" * sum(lens[:ci]), "-" * sum(lens[ci + 1:])
            if not a3m or not os.path.exists(a3m):
                # A chain with no alignment STILL needs one row of its own here. The old code
                # emitted nothing, on the assumption that the shared query line covered it --
                # it does not. ColabFold's `unserialize_msa` walks every row and routes it by
                # how many chains carry residues: the query line ">101\t102" has residues in
                # BOTH chains, so it goes to the PAIRED msa. Only single-chain rows reach the
                # UNPAIRED msa, and AlphaFold builds its features from the unpaired one. A
                # chain contributing no single-chain row therefore ends up with an empty MSA
                # and dies with "MSA 0 must contain at least one sequence" -- which ColabFold
                # catches per query, logs, and survives, so the step exits 0 having folded
                # NOTHING. Measured 2026-09-30: 6/6 complexes failed exactly this way.
                # Emitting the chain's own sequence padded over the other chains' columns
                # gives has_amino_acid=[False, True] -> one unpaired row, i.e. depth-1
                # single-sequence, which is precisely what a de novo binder should get.
                lines.append(">" + str(101 + ci))
                lines.append(left + chains[ci] + right)
                continue
            for name, s in _read_a3m(a3m):
                lines.append(">" + name)
                lines.append(left + s + right)
        with open(os.path.join(outdir, f"{design}.a3m"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        n += 1
    depth = len(_read_a3m(target_a3m)) if target_a3m and os.path.exists(target_a3m) else 0
    print(f"complex-a3m: {n} complex a3m -> {outdir} (target MSA depth {depth}, binder none)")
    if depth <= 1:
        raise SystemExit(
            f"complex-a3m: target MSA depth is {depth}. AF2 cannot fold this target without "
            f"an alignment (measured pLDDT ~32 / pTM ~0.2 at depth 1), so every downstream "
            f"interface metric would be computed on a misfolded target. Run the target_msa "
            f"step first; refusing to produce predictions that would look fine and be wrong.")


def parse_complex(indir, out, member=None, role=None):
    """Parse complex predictions; tag each record with its panel member when fanned out.

    `member`/`role` are what let the panel gate tell "design D against the human
    ortholog" apart from "design D against the counter-target" — without them every
    row would collapse onto the same design id and the counter-screen would be blind.
    """
    logd = _parse_log(indir)
    designs = set(logd) | {re.sub(r"_scores_rank_.*$", "", os.path.basename(j))
                           for j in glob.glob(os.path.join(indir, "*_scores_rank_*.json"))}
    recs = []
    for design in sorted(designs):
        s = logd.get(design) or _from_json(indir, design)
        rec = {"design": design, "plddt_complex": s.get("plddt"),
               "iptm": s.get("iptm"), "ptm": s.get("ptm")}
        if member:
            rec["member"] = member
            rec["role"] = role or "positive"
        recs.append(rec)
    if not recs:
        raise SystemExit(
            f"parse-complex: found 0 predictions in {indir}.\n"
            f"  colabfold_batch CATCHES per-query failures, logs them, and still exits 0, so\n"
            f"  an empty result dir means the step 'succeeded' having folded nothing. Check\n"
            f"  the step log for 'Could not generate input features' — e.g. 'MSA 0 must\n"
            f"  contain at least one sequence', which is what an a3m missing the binder's own\n"
            f"  row produces. Refusing to write an empty metrics.json that downstream gates\n"
            f"  would read as 'no design passed'.")
    json.dump(recs, open(out, "w"), indent=2)
    tag = f" [member={member}]" if member else ""
    print(f"parse-complex: {len(recs)} designs -> {out}{tag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prep-monomer"); a.add_argument("--indir"); a.add_argument("--out")
    a = sub.add_parser("parse-monomer"); a.add_argument("--indir"); a.add_argument("--fasta"); a.add_argument("--out")
    a = sub.add_parser("prep-complex"); a.add_argument("--survivors"); a.add_argument("--out")
    a.add_argument("--target-seq"); a.add_argument("--target-fasta")
    a.add_argument("--target-pdb"); a.add_argument("--target-chain", default="A")
    a.add_argument("--seq-source", default=None,
                   help="metrics.json to recover binder sequences from by design id, for a "
                        "second-stage refold whose survivors come from a gate")
    a.add_argument("--target-region", default=None,
                   help="lo-hi residue range to restrict the target sequence to (the design "
                        "region). Without it a full-ectodomain PDB yields the whole chain.")
    a = sub.add_parser("target-csv")
    a.add_argument("--pdb", required=True); a.add_argument("--chain", default="A")
    a.add_argument("--region", default=None); a.add_argument("--id", required=True)
    a.add_argument("--append", required=True)
    a = sub.add_parser("complex-a3m")
    a.add_argument("--fasta", required=True); a.add_argument("--outdir", required=True)
    a.add_argument("--target-a3m", default=None); a.add_argument("--binder-a3m", default=None)
    a = sub.add_parser("parse-complex"); a.add_argument("--indir"); a.add_argument("--out")
    a.add_argument("--member"); a.add_argument("--role", default="positive")
    n = ap.parse_args()
    if n.cmd == "prep-monomer": prep_monomer(n.indir, n.out)
    elif n.cmd == "parse-monomer": parse_monomer(n.indir, n.fasta, n.out)
    elif n.cmd == "prep-complex": prep_complex(n.survivors, n.out, n.target_seq, n.target_fasta,
                                               n.target_pdb, n.target_chain,
                                               n.target_region, n.seq_source)
    elif n.cmd == "target-csv": target_csv(n.pdb, n.chain, n.append, getattr(n,"id"), n.region)
    elif n.cmd == "complex-a3m": complex_a3m(n.fasta, n.outdir, n.target_a3m, n.binder_a3m)
    elif n.cmd == "parse-complex": parse_complex(n.indir, n.out, n.member, n.role)
