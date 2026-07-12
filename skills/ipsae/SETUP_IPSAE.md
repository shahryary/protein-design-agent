# Setting up IPSAE

IPSAE is two small NumPy scripts, so it is bundled into this skill folder rather than built
into its own container. The skill folder is mounted at `/skill` at run time, so the cloned
code is reachable inside any numpy-capable image (e.g. your `dimer.sif`).

## One-time setup

From the repo root:

```bash
git clone https://github.com/DunbrackLab/IPSAE skills/ipsae/IPSAE
```

This puts `ipsae.py` at `skills/ipsae/IPSAE/ipsae.py`, which the executor mounts at
`/skill/IPSAE/ipsae.py` — the default `ipsae.script` in `config/containers.yaml`.

If you committed the repo to GitHub and want IPSAE versioned with it, either add it as a
submodule (`git submodule add https://github.com/DunbrackLab/IPSAE skills/ipsae/IPSAE`) or
commit the two files directly.

## Container

`config/containers.yaml` -> `ipsae.sif` only needs numpy; point it at any such image. No
dedicated ipsae image is required. The per-structure call is:

```
python /skill/IPSAE/ipsae.py <pae_*_model_0.npz> <*_model_0.cif> <pae_cutoff> <dist_cutoff>
```

Cutoffs default to `10 10` for Boltz here; the IPSAE README's Boltz example uses `10 15` —
adjust via the step's `pae_cutoff` / `dist_cutoff` args if you prefer.
