---
name: ipsae
description: Primary interface selection metric (DunbrackLab ipSAE) computed on each predicted complex. Reads the PAE + structure (ColabFold PAE json @15 15, or Boltz pae npz + mmCIF @10 10) and yields ipSAE, pDockQ2, LIS, ipTM for gating and tie-breaking.
compatibility: clone DunbrackLab/IPSAE into skills/ipsae/IPSAE (see SETUP_IPSAE.md); it is mounted at /skill/IPSAE/ipsae.py, so any numpy image works (no dedicated ipsae .sif). The bundled ipsae_run.py finds each prediction's pae/cif/confidence files and runs ipsae.py.
---

# ipsae — interface confidence

`ipsae_run.py` walks the upstream predictions, and for each finds `pae_*_model_0.npz`,
`*_model_0.cif`, and `confidence_*_model_0.json`, copies the confidence json alongside the
cif (ipsae expects it locally), runs `python <ipsae.py> <npz> <cif> <pae_cut> <dist_cut>`,
and parses the summary table for the best (max) ipSAE plus pDockQ2 / LIS / ipTM into
metrics.json. Cutoffs default to 10 10 for Boltz and 15 15 for ColabFold (`source` arg).
