---
name: analysis
description: Parse, filter, rank, and report on binder design metrics. Use this for every non-container step — the gate that drops designs failing interface thresholds, the consensus merge between AF2 and Boltz-2, and the final ranked report. Runs in-process, not in a container.
---

# Analysis — gating, consensus, ranking, reporting

This skill is the domain brain of the pipeline. Unlike the tool skills it runs
in-process (see `metrics.py`); the runner calls it for any step with `skill: analysis`.

## Roles
- **Gate** (step has `filter:`): reads upstream `metrics.json`, keeps designs passing a
  boolean expression over fields like `pae_interaction`, `plddt_binder`, `rmsd`.
- **Consensus + report** (step has `rank_by:`): merges metrics from multiple upstream
  steps (e.g. ColabFold + Boltz-2) by design id, ranks, and writes `report.md`/`report.json`.

## Metric meanings (binders)
- `pae_interaction` < 10 — primary go/no-go.
- `plddt_binder` > 80 — binder folds confidently.
- `rmsd` < 1.0 Å — prediction matches the designed backbone.
- `iptm` (Boltz-2) — orthogonal interface confidence; require agreement with AF2.

## Security note
`filter` expressions are evaluated. Treat the pipeline YAML as trusted config and never
populate filter strings from untrusted/agent-free-text input without sandboxing.
