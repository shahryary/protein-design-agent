# Protein Design Agent

[![Tests](https://github.com/shahryary/protein-design-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/shahryary/protein-design-agent/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)

**A Python framework for inspecting, running, and comparing protein design workflows.**

A workflow describes which tools to call and how their outputs connect. A target
specification describes the inputs. Change one without editing the other, then
follow each candidate through the workflow by its design ID.

The framework gives a researcher or an external agent the same interface.
Each [skill](skills/README.md) pairs instructions with a Python adapter. The
runner executes a reviewed workflow without a language model. This repository
doesn't include an autonomous planner or require an API key for the demo.

[Try the demo](#try-the-demo) · [Compare workflows](#compare-workflows) · [Read the results](#read-the-results) · [Run with your own tools](#run-with-your-own-tools) · [Contribute](#contribute)

## Try the demo

Use Python 3.10 or newer in a fresh environment. From a checkout of this
repository, install the package and run the example below. The default
`mock` profile simulates external tools. It needs no structure files, model
weights, containers, or GPU.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
python bin/campaign.py --profile mock \
  --target targets/example_generic.yaml \
  --pipeline pipelines/binder_rfdiffusion.yaml
```

The example supplies its own annotations, so the runner skips the `hotspots`
step:

```
  [gate] 12 -> 9 after filter -> 9 kept
  [report] report: 9 designs ranked by ipsae
run_id  : 20261217-095244-2252
steps   : backbones, pilot_filter, sequences, fold_monomer, monomer_gate, ...
skipped : hotspots
summary : outputs/runs/<run_id>/campaign.json
```

The ranked table is `outputs/runs/<run_id>/report/report.md`.

> **The demo produces synthetic data.** It exercises dependency ordering,
> filters, and reporting. Counts and scores from simulated steps have no
> biological interpretation.

## Compare workflows

| Workflow | What changes | Example input |
| --- | --- | --- |
| [RFdiffusion](pipelines/binder_rfdiffusion.yaml) | Separate backbone, sequence, and prediction steps | [Single target](targets/example_generic.yaml) |
| [BoltzGen](pipelines/binder_boltzgen.yaml) | A single generation step followed by the shared evaluation stages | [Single target](targets/example_generic.yaml) |
| [Panel](pipelines/binder_panel.yaml) | Per-member evaluation and a combined decision for each design | [Two positives and one negative](targets/example_panel_crossreactive.yaml) |

```mermaid
flowchart LR
    W[Workflow] --> R[Runner]
    T[Target or panel] --> R
    R --> S[Skill adapter]
    S --> E[Mock or external executor]
    E --> M[Step outputs]
    M --> A[Filter and rank]
    A --> F[Report]
```

The panel example distinguishes the member used for generation from those
used for evaluation. Inspect its roles before running it.

```bash
python bin/panel.py --target targets/example_panel_crossreactive.yaml
python bin/campaign.py --profile mock \
  --target targets/example_panel_crossreactive.yaml \
  --pipeline pipelines/binder_panel.yaml
```

The validator marks placeholder files as missing. That is expected in the
demo. Add `--check-files` to require the referenced files to exist.

## Read the results

Each run writes to `outputs/runs/<run_id>/`: `campaign.json` at the top, then
one directory per step holding that step's own files.

| File | Question it answers |
| --- | --- |
| `campaign.json` | Which workflow, profile, and steps ran? |
| `_manifest.json` | Which skill, arguments, and dependencies did a completed step use? |
| `metrics.json` | Which records did this step emit? |
| `panel_verdicts.json` | Which panel rule accepted or rejected each design? |
| `report.md` and `report.json` | What is the final order, in human-readable and machine-readable form? |

Use `--dry-run` for a command preview. Steps that depend on files from a
previous stage may be unavailable in the preview. To continue an interrupted
run, repeat its command with `--resume --run-id <id>`. Resume trusts completion
manifests. Start a fresh run if inputs, software, or workflow settings change.

## Run with your own tools

The public templates carry keys and no values, so a checkout runs the demo and
nothing else. To execute real tools, copy each template beside itself as
`config/containers.local.yaml` and `config/profiles.local.yaml` and fill in the
values. Git ignores both. `load_config` merges mappings recursively, so an
override supplies only the keys it changes.

An image entry takes `sif` (required) and `binds` (`host:container` mounts
applied to every call for that image). Its remaining keys are paths *inside*
your image, which differ per build and are never rewritten:

| Image key | Keys it reads |
| --- | --- |
| `rfdiffusion` | `script`, `model_dir`, `ckpt`, `schedule_dir` |
| `proteinmpnn` | `script_vanilla`, `script_dlbd` |
| `colabfold` | `binary`, `data`, `search_binary`, `script_af2ig`, `msa_*` |
| `boltz2`, `boltzgen` | `binary`, `cache`, and for BoltzGen `moldir`, `*_ckpt` |
| `opendde` | `binary`, `data_root`, `checkpoint`, `gpu_type` |
| `ipsae` | `script` |
| `pilot`, `pymol`, `hotspot_finder` | `sif` only |

A profile takes `executor` plus `runs_dir`, and for `slurm` also `partition`,
`gpu_type`, `gpu_exclude`, `account`, and `poll_s`. Pin `gpu_type`: an untyped
request can land on an older card that reports the same memory.

```bash
python bin/doctor.py          # check images, in-container paths, and the scheduler
python bin/campaign.py --profile slurm --dry-run \
  --target targets/<your_target>.yaml --pipeline pipelines/binder_rfdiffusion.yaml
```

Verify a new target with `--dry-run` before committing GPU time to it.

## Scope and privacy

- **External execution** requires separately supplied tools, images, model
  files, and input data. The public configuration contains no deployment
  settings. The command-line examples use the repository checkout.
- **Private configuration** belongs in `containers.local.yaml` and
  `profiles.local.yaml` alongside the corresponding templates. Git ignores
  these files. The mock profile ignores local overrides.
- **Trusted inputs only.** Workflow expressions are evaluated, and adapters
  construct commands. Review agent-generated workflows before execution.
  External tools may use network services. Review their data handling before
  supplying confidential sequences. Logs, previews, and summaries can contain
  private settings and inputs.
- **Research limits.** Prediction scores and panel decisions cannot establish
  binding, specificity, or experimental performance. The prediction and pocket
  discovery modes of the hotspot adapter are placeholders. Real BoltzGen runs
  require a separate tool-specific input file.

## Contribute

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Start with the [skill catalog](skills/README.md), [job interface](core/jobspec.py),
and [runner](core/runner.py). Give each new adapter a short usage guide,
a command builder, and a test using synthetic inputs. The [analysis scripts](analysis)
are separate utilities. Their optional dependencies are available through the
`analysis` extra.

## License

The framework is distributed under the [GNU GPL v3](LICENSE). External tools,
model weights, and datasets have their own licenses.
