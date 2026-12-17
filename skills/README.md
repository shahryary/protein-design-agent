# Skill catalog

The runner loads each tool by its workflow name. Each guide describes the
adapter, its inputs, and any dependencies. A builder returns a `JobSpec` to
the selected executor. Analysis runs in the Python process.

| Skill | Role |
| --- | --- |
| [hotspot_finder](hotspot_finder/SKILL.md) | Read annotations or inspect a supplied complex |
| [rfdiffusion](rfdiffusion/SKILL.md) | Backbone generation |
| [pilot_filter](pilot_filter/SKILL.md) | Backbone filtering |
| [proteinmpnn](proteinmpnn/SKILL.md) | Sequence generation |
| [boltzgen](boltzgen/SKILL.md) | Alternative generation workflow |
| [colabfold](colabfold/SKILL.md) | Structure prediction and alignment inputs |
| [boltz2](boltz2/SKILL.md) | Additional structure prediction |
| [pymol_triage](pymol_triage/SKILL.md) | Interface measurements |
| [ipsae](ipsae/SKILL.md) | Interface scores with a [separate tool](ipsae/SETUP_IPSAE.md) |
| [analysis](analysis/SKILL.md) | Filters, panel decisions, ranking, and reporting |
| [his_switch](his_switch/SKILL.md) | Optional position constraints |
| [opendde](opendde/SKILL.md) | Optional all-atom prediction adapter |

The last two adapters are independent of the three example workflows.
