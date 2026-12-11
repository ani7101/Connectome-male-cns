---
name: swarm-layer
description: Execute a connectome dependency wave using /swarm with strict non-overlapping file ownership, workspace="share" merge protocol, pytest gates, and atomic git commits between waves.
---

# Swarm Layer Execution

Use this skill when coordinating `/swarm` workers across the dependency waves of `connectome`.

## Dependency Waves & Ownership

Advance strictly one wave at a time; never start Wave `k+1` until Wave `k` passes `pytest -v` and its atomic commits land:

| Wave | Workers | Disjoint File Ownership | Atomic Commits |
|---|---|---|---|
| **Wave 0** | `scaffold`, `skills`, `verifier` | `.gitignore`, `pyproject.toml`, `src/connectome/__init__.py`, `src/connectome/types.py`, `tests/test_types.py`; `AGENTS.md`, `.agents/skills/*/SKILL.md` | 1. `chore: scaffold connectome package and frozen types`<br>2. `chore(skills): add AGENTS.md and 4 workspace skills` |
| **Wave 1** | `worker-data`, `worker-wiring` | `src/connectome/data.py` + `tests/test_data.py`; `src/connectome/wiring.py` + `tests/test_wiring.py` | 3. `feat(data): ...`<br>4. `feat(wiring): ...`<br>5. `test(wiring): ...` |
| **Wave 2** | `worker-sim` -> `worker-expts` | `src/connectome/sim.py` + `tests/test_sim.py`; `src/connectome/experiments.py` + `tests/test_experiments.py` | 6. `feat(sim): ...`<br>7. `feat(experiments): ...` |
| **Wave 3** | `worker-runner`, `worker-spectral` | `src/connectome/runner.py` + `tests/test_runner.py`; `src/connectome/spectral.py` + `tests/test_spectral.py` | 8. `feat(runner): ...`<br>9. `feat(spectral): ...` |
| **Wave 4** | `worker-agg`, `worker-appendix` -> `worker-results` | `aggregate.py` + test; `appendix.py` + test; `results.py` + test | 10. `feat(aggregate): ...`<br>11. `feat(appendix): ...`<br>12. `feat(results): ...` |
| **Wave 5** | `worker-hyp`, `worker-rl` | `hypothesis.py` + test; `rl.py` + test | 13. `feat(hypothesis): ...`<br>14. `feat(rl): ...` |
| **Wave 6** | Coordinator | `scripts/run_pipeline.py` | 15. `feat(cli): minimal end-to-end plug-and-play pipeline entrypoint` |

## Protocol

1. **Strict disjoint ownership**: assign exact file paths to every worker in its brief. Two workers must never edit the same file simultaneously.
2. **Workspace mode**:
   - Use `workspace="share"` when parallel workers edit or build code at the same time; merge/land each worker's changes into the coordinator working copy before calling `swarm(action="kill")`.
   - Use default `workspace="inherit"` only for read-only verifiers or strictly disjoint file sets with no shared build/cache writes.
3. **Peer-to-peer handoffs**: workers post `@verifier [ready] <files + test summary>` on completion; only `@verifier` (or the final owner) tags `@coordinator [done]` after the wave gate passes.
4. **Wave gate before commit**:
   - Run `python3 -m pytest -v`.
   - Verify no edits inside `reference/` and no upward cross-layer imports.
   - Stage only the wave's owned files explicitly (`git add <files>`) and create atomic commits in dependency order.

## Validation Commands

```bash
python3 -m pytest -v
git status -s
git log --oneline -n 5
```
