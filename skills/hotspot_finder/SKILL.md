---
name: hotspot_finder
description: Find (or confirm) the target residues to design a binder against — the epitope/hotspots that anchor RFdiffusion and BoltzGen. Use as step 0 when the binding site isn't already known. Methods: extract from a known complex, predict from the target structure with a geometric DL model, detect pockets, or pass through a user-supplied set. Writes the hotspots into the shared target spec for every downstream step.
compatibility: `given`/`from_complex` need only biopython; `predict` needs a hotspot model (Surf2Spot/ScanNet/PeSTo) in the image; `pocket` needs fpocket/CASTp.
---

# hotspot_finder — define where to bind (step 0)

Hotspots anchor de novo binder design; their quality drives success. This step writes a
`target_update.json` that the runner merges into the shared spec, so RFdiffusion,
pilot_filter, pymol_triage and BoltzGen all target the same residues.

## Methods (`method=`, or `hotspot_method` in the target spec)
- `given` — use the spec's hotspots as-is. Default when hotspots are already provided.
- `from_complex` — take target residues within `cutoff` Å (default 5) of a partner chain in
  the same PDB. The gold standard when a co-structure exists; consider refining with Rosetta
  alanine scanning to keep the energetically hot residues.
- `predict` — structure-only prediction of binder hotspots. Wire one of Surf2Spot (purpose-
  built for binder/nanobody hotspots), ScanNet, or PeSTo into the image; take the top patch.
  Default when no hotspots are given.
- `pocket` — cavity detection (fpocket / CASTp) for concave druggable sites.

## Target spec fields it reads
`target_pdb`, `target_chain`, `partner_chain` (for from_complex), `hotspots` (for given),
`hotspot_method`.

## Output
- `hotspots.json` — the chosen set + method.
- `target_update.json` — `{hotspots[, region]}` merged into the spec for downstream steps.
