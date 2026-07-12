#!/usr/bin/env python3
"""Run DunbrackLab ipSAE on each Boltz prediction -> metrics.json.

For every pae_*_model_0.npz under --indir, locate the sibling *_model_0.cif and
confidence_*_model_0.json, copy the confidence json next to the cif (ipsae expects it in
CWD), run `python <ipsae.py> <pae.npz> <cif> <pae_cut> <dist_cut>`, then parse the ipSAE
summary table for the best (max) ipSAE and its pDockQ2 / LIS / ipTM.
"""
import argparse, glob, json, os, re, shutil, subprocess


def _parse_table(txt):
    """Return the max-ipSAE row as a dict of the numeric columns we care about."""
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = next((l for l in lines if re.search(r"\bipSAE\b", l)), None)
    if not hdr:
        return {}
    cols = hdr.split()
    idx = {c: i for i, c in enumerate(cols)}
    def col(row, *names):
        for n in names:
            if n in idx and idx[n] < len(row):
                try:
                    return float(row[idx[n]])
                except ValueError:
                    pass
        return None
    best = {}
    for l in lines[lines.index(hdr) + 1:]:
        row = l.split()
        v = col(row, "ipSAE")
        if v is None:
            continue
        if not best or v > best.get("ipsae", -1):
            best = {"ipsae": v, "pdockq2": col(row, "pDockQ2", "pDockQ_2"),
                    "lis": col(row, "LIS"), "iptm": col(row, "ipTM_af", "ipTM")}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True); ap.add_argument("--outdir", required=True)
    ap.add_argument("--ipsae", required=True)            # path to ipsae.py (in-container)
    ap.add_argument("--pae", default="10"); ap.add_argument("--dist", default="10")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    if not os.path.exists(a.ipsae):
        raise SystemExit(
            f"ipsae.py not found at {a.ipsae}. Clone it into the skill folder:\n"
            f"  git clone https://github.com/DunbrackLab/IPSAE skills/ipsae/IPSAE\n"
            f"(it is then mounted at /skill/IPSAE/ipsae.py). Or set containers.yaml "
            f"`ipsae.script` to an in-container path.")

    recs = []
    for npz in sorted(glob.glob(os.path.join(a.indir, "**", "pae_*_model_0.npz"), recursive=True)):
        d = os.path.dirname(npz)
        design = re.sub(r"^pae_", "", re.sub(r"_model_0\.npz$", "", os.path.basename(npz)))
        cifs = glob.glob(os.path.join(d, f"*{design}*_model_0.cif")) or \
               glob.glob(os.path.join(d, "*_model_0.cif"))
        confs = glob.glob(os.path.join(d, "confidence_*_model_0.json"))
        if not cifs:
            recs.append({"design": design, "ipsae_error": "no cif"}); continue
        cif = cifs[0]
        if confs:
            dst = os.path.join(d, os.path.basename(confs[0]))
            if os.path.abspath(confs[0]) != os.path.abspath(dst):   # already in cwd -> skip
                shutil.copy(confs[0], dst)
        try:
            r = subprocess.run(["python", a.ipsae, npz, cif, a.pae, a.dist],
                               cwd=d, capture_output=True, text=True, timeout=600)
            txt = r.stdout
            for t in sorted(glob.glob(os.path.join(d, f"*_{a.pae}_{a.dist}.txt"))):
                if "byres" not in t:
                    txt += "\n" + open(t).read()
            recs.append({"design": design, **_parse_table(txt)})
        except Exception as e:
            recs.append({"design": design, "ipsae_error": str(e)})
    json.dump(recs, open(os.path.join(a.outdir, "metrics.json"), "w"), indent=2)
    print(f"ipsae: scored {len(recs)} complexes -> {a.outdir}/metrics.json")


if __name__ == "__main__":
    main()
