# protein-agent

**A skills-based, container-native agent framework for de novo protein binder design.**

`protein-agent` turns a binder-design campaign into a small DAG of composable *skills* —
one per tool (RFdiffusion, ProteinMPNN, ColabFold, Boltz-2, BoltzGen, ipSAE, PyMOL …) —
that run on local, SLURM, or cloud backends through a single interface. The pipelines are
deterministic and reproducible and run **without** any LLM; an optional Claude Agent SDK
layer sits on top to plan a campaign, launch it, and interpret the ranked results.

> Design against **any** target: everything target-specific (chains, epitope region,
> hotspots, binder length) lives in a small per-target spec, and an optional `hotspot_finder`
> step can discover the epitope when you don't already know it.

---

## Contents

- [Why](#why)
- [Architecture](#architecture)
- [The design pipeline](#the-design-pipeline)
- [Repository layout](#repository-layout)
- [Quickstart](#quickstart)
- [Designing any target](#designing-any-target)
- [Skills](#skills)
- [Selection metrics](#selection-metrics)
- [Execution profiles](#execution-profiles)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

---

## Why

De novo binder tools each carry their own undocumented quirks — input formats, contig and
hotspot syntax, which flags matter, how to read the score files. `protein-agent` captures
that knowledge once per tool in a `SKILL.md`, wraps the actual invocation in a thin
`run.py`, and lets a backend-blind runner chain them into a pipeline. Three properties fall
out of that design:

- **Portable.** A skill emits a backend-agnostic job; `.sif` paths live in one config file,
  so the same pipeline runs unchanged on a workstation, a SLURM cluster, or the cloud.
- **Reproducible.** Every step writes a provenance manifest; pin container digests, seeds,
  and parameters for a campaign you can cite.
- **Testable.** A mock executor fabricates outputs so the whole DAG — gates and report
  included — runs in CI with no GPU.

## Architecture

```mermaid
flowchart TB
    AG["<b>Agent layer</b> · optional<br/>Claude Agent SDK — plan · submit · read results"]
    RUN["<b>Orchestration</b><br/>core/runner.py — DAG · provenance · target spec"]
    EX["<b>Executors</b> · backend-blind<br/>Local (apptainer) · SLURM · Mock"]
    BK["<b>Compute backends</b> · .sif containers<br/>RFdiffusion · ProteinMPNN · ColabFold<br/>Boltz-2 · BoltzGen · ipSAE · PyMOL"]
    SK[("skills/<br/>SKILL.md + run.py")]
    ST[("runs/ store<br/>artifacts + provenance")]

    AG --> RUN
    SK -. defines steps .-> RUN
    RUN --> EX
    EX --> BK
    BK --> ST
    ST -. results .-> AG
```

The runner never knows what RFdiffusion or ipSAE *are* — that knowledge lives entirely in
the skill folders. Long-running GPU work is dispatched to an executor and polled, rather
than held open by the agent loop, which is what keeps multi-hour jobs and the (optional)
agent cleanly separated.

## The design pipeline

Two interchangeable front-ends — classic **RFdiffusion + ProteinMPNN**, or end-to-end
**BoltzGen** — converge on one shared validation tail, so designs are ranked identically no
matter how they were generated. Diamonds are filter gates.

```mermaid
flowchart TB
    H["hotspot_finder · <i>optional</i><br/>from_complex · predict · pocket"]

    %% Path A — RFdiffusion
    H --> BB["RFdiffusion<br/>backbones"]
    BB --> PF["pilot_filter<br/>top-N backbones"]
    PF --> SEQ["ProteinMPNN<br/>sequences (target fixed)"]
    SEQ --> FM["ColabFold<br/>monomer"]
    FM --> MG{"monomer_gate<br/>pLDDT &gt; 80"}
    MG --> PC

    %% Path B — BoltzGen
    H --> BG["BoltzGen<br/>end-to-end"]
    BG --> PC["ColabFold<br/>complex + full PAE"]

    %% Shared validation tail
    PC --> PT["pymol_triage<br/>specificity · BSA · Hbonds · clashes · pLDDT"]
    PT --> CG{"complex_gate"}
    CG --> RB["Boltz-2<br/>refold → cif for ipSAE"]
    RB --> SC["ipSAE<br/>score"]
    SC --> G{"gate<br/>ipSAE &gt; 0.7"}
    G --> RP["ranked report"]

    classDef gate fill:#fff3cd,stroke:#d39e00,color:#222;
    class MG,CG,G gate;
```

`pilot_filter` is geometry-only (no sequence), so it runs before ProteinMPNN; `fold_monomer`
runs after, where a sequence exists to fold. `pymol_triage` is complementary to ipSAE —
ipSAE judges interface *confidence*, the PyMOL triage judges whether it is the *right*
interface (on-epitope, well-packed).

## Repository layout

```
protein-agent/
├── README.md
├── pyproject.toml
├── config/
│   ├── containers.yaml          # .sif paths — the ONLY place they live
│   └── profiles.yaml            # local / slurm / mock execution profiles
├── core/                        # backend-blind engine (tool-agnostic)
│   ├── jobspec.py               # JobSpec · StepContext · JobResult
│   ├── executors.py             # LocalExecutor (apptainer) · SlurmExecutor · MockExecutor
│   ├── skills.py                # dynamic skill loader
│   └── runner.py                # DAG runner · provenance · target-spec threading
├── skills/                      # one folder per tool = SKILL.md (how) + run.py (build job)
│   ├── hotspot_finder/          # step 0 — define the epitope
│   │   ├── SKILL.md
│   │   ├── run.py
│   │   └── find_hotspots.py
│   ├── rfdiffusion/             SKILL.md + run.py
│   ├── pilot_filter/            # backbone triage (bundles your analyze_pilot_results.py)
│   │   ├── SKILL.md
│   │   ├── run.py
│   │   ├── pilot_run.py
│   │   └── analyze_pilot_results.py
│   ├── proteinmpnn/             SKILL.md + run.py
│   ├── colabfold/               SKILL.md + run.py   (monomer · complex · af2_initial_guess)
│   ├── pymol_triage/            # interface triage (bundles your triage_interface_pymol.py)
│   │   ├── SKILL.md
│   │   ├── run.py
│   │   └── triage_interface_pymol.py
│   ├── ipsae/                   SKILL.md + run.py
│   ├── boltz2/                  SKILL.md + run.py
│   ├── boltzgen/                SKILL.md + run.py
│   └── analysis/                SKILL.md + metrics.py   (in-process: gates · ranking · report)
├── pipelines/
│   ├── binder_rfdiffusion.yaml  # Path A
│   └── binder_boltzgen.yaml     # Path B
├── targets/                     # per-target design specs — design ANY target
│   ├── nipah_8xpy.yaml
│   └── example_generic.yaml
└── tests/
    └── test_binder_pipeline_mock.py   # both paths, end-to-end, no GPU
```

## Quickstart

```bash
# Python 3.10+
pip install -e .            # installs pyyaml; biopython recommended for real runs

# Run both pipelines end-to-end on the mock executor (no GPU, no containers):
python tests/test_binder_pipeline_mock.py
```

Expected output:

```
OK  Path A (RFdiffusion): complex_gate kept N, ipSAE gate kept M
OK  Path B (BoltzGen):    complex_gate kept N, ipSAE gate kept M
```

For a real run, point `config/containers.yaml` at your `.sif` images and pass a target spec:

```python
import yaml
from core.executors import LocalExecutor
from core.runner import run_pipeline

containers = yaml.safe_load(open("config/containers.yaml"))
target = yaml.safe_load(open("targets/nipah_8xpy.yaml"))
run_pipeline("pipelines/binder_rfdiffusion.yaml", LocalExecutor(containers), target=target)
```

Switch `LocalExecutor` → `SlurmExecutor` (with the `slurm` profile) to run the identical
pipeline on a cluster.

## Designing any target

Everything target-specific lives in a `targets/*.yaml` spec; the pipelines and skills are
generic. To design against a new target, write a spec and point `run_pipeline` at it:

```yaml
# targets/my_target.yaml
name: my_target
target_pdb: /abs/path/my_target.pdb
target_chain: A
binder_chain: B
binder_len: [60, 120]
hotspot_method: predict        # discover the epitope from structure
# hotspots: [496, 504, 530]    # …or provide them and use hotspot_method: given
# partner_chain: C             # …or extract from a complex with hotspot_method: from_complex
```

The hotspot set is defined **once** in the spec and shared by RFdiffusion, `pilot_filter`,
and `pymol_triage` — no more disagreement between scripts.

### Tuning tool parameters

Each tool exposes its common parameters in the pipeline step's `args:`, with sensible
defaults — RFdiffusion (`n`, `noise_ca`, `noise_frame`, `seed`, `contig`), ProteinMPNN
(`mode`, `model_name`, `temps` (a list for a temperature sweep), `num_seq_per_bb`,
`batch_size`, `save_score`, `design_chains`), BoltzGen (`n`, `protocol`), and so on. Any flag
not named explicitly can be passed through verbatim via `extra:` (a list of raw CLI tokens),
so you never have to edit code to set an option:

```yaml
- id: backbones
  skill: rfdiffusion
  args:
    n: 5
    noise_ca: 0.25
    noise_frame: 0.25
    seed: 42
    extra: ["+inference.some_override=value"]
```

In-container fixed paths — RFdiffusion `model_dir`/`schedule_dir`, BoltzGen
`design_ckpt`/`ifold_ckpt`/`folding_ckpt`/`cache`/`moldir`, etc. — live in
`config/containers.yaml`, since they are properties of your image. The target spec supplies
the contig (`target_range` or a full `contig`), chains, hotspots, and binder length. Together
these reproduce a hand-written command exactly while keeping it adjustable per campaign.

### Finding hotspots

**`hotspot_finder` is optional and skipped by default.** If your target spec already lists
`hotspots`, the step is skipped (no container needed) and those hotspots are used directly.
It runs only when the spec has no hotspots, or when you ask for it explicitly:

```python
# discover hotspots even if some are present:
run_pipeline("pipelines/binder_rfdiffusion.yaml", executor, target=target, find_hotspots=True)
```

When it does run, `hotspot_finder` supports four methods:

| Method | When | Status |
|---|---|---|
| `given` | epitope already known | ✅ implemented |
| `from_complex` | a co-structure exists (extract residues near a partner chain; optionally refine by alanine scanning) | ✅ implemented (needs biopython) |
| `predict` | no known site — geometric DL on the target surface (Surf2Spot / ScanNet / PeSTo) | 🔌 wire a model into the image |
| `pocket` | concave druggable cavity (fpocket / CASTp) | 🔌 wire a tool into the image |

A discovered set is written back into the shared spec, so RFdiffusion uses it automatically.

## Skills

| Skill | Role | Container |
|---|---|---|
| `hotspot_finder` | define the epitope (step 0) | `hotspot_finder` |
| `rfdiffusion` | generate binder backbones against the target | `rfdiffusion` |
| `pilot_filter` | backbone triage — hotspot contacts, Rg, size → top-N | `pilot` |
| `proteinmpnn` | sequence design with the target fixed | `proteinmpnn` |
| `colabfold` | monomer cull + complex prediction (full PAE) | `colabfold` |
| `pymol_triage` | interface quality + epitope specificity | `pymol` |
| `ipsae` | primary interface selection metric | `ipsae` |
| `boltz2` | orthogonal co-fold of survivors | `boltz2` |
| `boltzgen` | end-to-end generation (Path B) | `boltzgen` |
| `analysis` | gates, consensus, ranking, reporting | — (in-process) |

Each skill is a folder with a `SKILL.md` (when to use it, the parameters that matter, the
gotchas) and a `run.py` that builds the job. The `analysis` skill is the exception — it runs
in-process and owns the filtering/ranking logic in `metrics.py`.

## Selection metrics

**ipSAE** (DunbrackLab/IPSAE) is the primary gate (`ipsae > 0.7`). It is computed on the
full PAE matrix and also yields pDockQ2 and LIS for tie-breaking; because it reads both
ColabFold PAE json and Boltz npz, the Boltz-2 consensus is scored with the *same* metric.

**PyMOL interface triage** adds what ipSAE can't see: epitope **specificity** (how much of
the interface lands in your target region), buried surface area, H-bonds, interchain
clashes, and interface pLDDT — the `complex_gate` filters on these.

**Provenance.** Each step writes `_manifest.json` (skill, args, upstream, timestamp). Pin
container digests and seeds for a reproducible campaign.

## Execution profiles

`config/profiles.yaml` selects the executor:

- `local` — `apptainer exec --nv` via subprocess, with the skill's own folder bind-mounted
  so bundled scripts are reachable.
- `slurm` — emits an `sbatch` script per step (partition, GPUs, memory, walltime).
- `mock` — runs no compute; fabricates plausible outputs for CI.

### In-container paths and mountpoints

Apptainer can't always create a deep host path (e.g. `/home/you/proj/runs/<id>`) as a bind
target inside an image, so the executors mount at **fixed mountpoints** and rewrite commands
to match:

| Host | Mounted at | Holds |
|---|---|---|
| `run_dir` | `/work` | all run artifacts (backbones, sequences, predictions) |
| the active skill folder | `/skill` | bundled scripts (e.g. `pilot_run.py`) |
| the target PDB's directory | `/inputs` | the input structure |

You never write these paths yourself — skills emit host paths and the executor translates
them. **But the tool/script paths in `config/containers.yaml` (`script`, `script_vanilla`,
`binary`, `ckpt`, …) are *in-container* paths specific to YOUR image and are NOT translated.**
The defaults (e.g. `/opt/ProteinMPNN/protein_mpnn_run.py`) are guesses — set each to where the
tool actually lives inside your `.sif`, e.g. `apptainer exec your.sif which colabfold_batch`
or `apptainer exec your.sif ls /path/to/ProteinMPNN`.

## Configuring containers

`config/containers.yaml` is the single place that adapts the framework to *your* `.sif`
images. Skills reference a container **key** (e.g. `rfdiffusion`), never a path, and each
entry can declare host bind-mounts and the in-container exec paths that differ per build:

```yaml
rfdiffusion:
  sif: /opt/sif/rfdiffusion.sif
  binds:
    - /mnt/hpc/ai_models/model/RFDiffusion-weights:/model   # host:container mounts
  script: /app/RFdiffusion/scripts/run_inference.py         # in-container entry point
  ckpt:   /model/Complex_beta_ckpt.pt                        # points into the bind above
```

- **`binds`** are added to every `apptainer exec --bind` for that image, on both the local
  and SLURM executors — this is how Singularity sees your model-weight and data directories
  (e.g. `--bind /mnt/hpc/.../RFDiffusion-weights:/model`).
- **Exec paths** (`script`, `binary`, `ckpt`, `script_dlbd`, `script_vanilla`,
  `script_af2ig`, …) are read by the skill's `run.py`, with sensible defaults, so you adjust
  them once here instead of editing code when your image lays files out differently.

## Roadmap

- [ ] Survivor propagation: have gates emit a surviving-ID list the next step consumes, so
      the pilot / monomer / complex culls actually reduce downstream GPU.
- [ ] Wire a real `predict` hotspot model (Surf2Spot/ScanNet/PeSTo) and `pocket` tool.
- [ ] Content-addressed caching keyed on (inputs + params + container digest).
- [ ] Durable orchestration (Prefect/Temporal) so multi-hour jobs survive restarts.
- [ ] Claude Agent SDK layer: read a target spec, choose a pipeline, report back.

## Acknowledgements

This framework orchestrates outstanding open tools — please cite the originals when you use
them:

- **RFdiffusion** — Watson et al., *Nature* 2023 · github.com/RosettaCommons/RFdiffusion
- **ProteinMPNN** — Dauparas et al., *Science* 2022 · github.com/dauparas/ProteinMPNN
- **ColabFold / AlphaFold2** — Mirdita et al., *Nat. Methods* 2022 · github.com/sokrypton/ColabFold
- **Boltz-2 / Boltz** — github.com/jwohlwend/boltz
- **BoltzGen** — end-to-end generative binder design
- **ipSAE** — Dunbrack · github.com/DunbrackLab/IPSAE
- **dl_binder_design** — Bennett et al. · github.com/nrbennet/dl_binder_design
- **PyMOL** — Schrödinger, LLC · pymol.org
- Hotspot prediction: **Surf2Spot**, **ScanNet**, **PeSTo**, **MaSIF**, **fpocket**

The bundled `analyze_pilot_results.py` and `triage_interface_pymol.py` added bymyself and are included as the reference `pilot_filter` and
`pymol_triage` skills.

## License

see `LICENSE`. Note that the orchestrated tools carry
their own licenses.
