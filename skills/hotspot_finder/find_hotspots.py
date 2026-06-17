#!/usr/bin/env python3
"""Find candidate hotspots for binder design and write them into the target spec.

Methods:
  given        — echo the spec's hotspots (target whose epitope is already known).
  from_complex — extract target residues within `cutoff` of a partner chain in the same
                 PDB (the gold-standard epitope when a complex is available).
  predict      — structure-only ML prediction of binder hotspots (Surf2Spot / ScanNet /
                 PeSTo). STUB: wire the tool inside the hotspot_finder image.
  pocket       — cavity detection (fpocket / CASTp). STUB.

Writes hotspots.json (record) and target_update.json ({hotspots[, region]}); the runner
merges target_update.json into the shared spec so downstream steps see the hotspots.
"""
import argparse
import json
import os


def from_complex(target_pdb, target_chain, partner_chain, cutoff):
    from Bio.PDB import PDBParser, NeighborSearch
    model = PDBParser(QUIET=True).get_structure("x", target_pdb)[0]
    partner_atoms = [a for a in model[partner_chain].get_atoms() if a.element != "H"]
    ns = NeighborSearch(partner_atoms)
    hot = []
    for res in model[target_chain]:
        if any(ns.search(a.coord, cutoff) for a in res if a.element != "H"):
            hot.append(res.id[1])
    return sorted(hot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="given")
    ap.add_argument("--target-pdb", default="")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--partner-chain", default=None)
    ap.add_argument("--given-hotspots", default="")
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()

    region = None
    if a.method == "given":
        hot = [int(x) for x in a.given_hotspots.split(",") if x.strip()]
    elif a.method == "from_complex":
        hot = from_complex(a.target_pdb, a.target_chain, a.partner_chain, a.cutoff)
        hot = hot[: a.top_k] if a.top_k else hot
        if hot:
            region = f"{min(hot)}-{max(hot)}"
    elif a.method == "predict":
        raise SystemExit("predict: wire Surf2Spot / ScanNet / PeSTo into the hotspot_finder image")
    elif a.method == "pocket":
        raise SystemExit("pocket: wire fpocket / CASTp into the hotspot_finder image")
    else:
        raise SystemExit(f"unknown method {a.method}")

    os.makedirs(a.outdir, exist_ok=True)
    update = {"hotspots": hot}
    if region:
        update["region"] = region
    json.dump({"method": a.method, **update},
              open(os.path.join(a.outdir, "hotspots.json"), "w"), indent=2)
    json.dump(update, open(os.path.join(a.outdir, "target_update.json"), "w"), indent=2)
    print(f"hotspot_finder[{a.method}]: {hot}  region={region}")


if __name__ == "__main__":
    main()
