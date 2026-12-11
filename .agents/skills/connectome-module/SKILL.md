---
name: connectome-module
description: Create, modify, or review any module under src/connectome/ while enforcing frozen types.py contracts, zero upward cross-layer imports, minimal LOC (~60-150), matching tests, and atomic git commits.
---

# Connectome Module Authoring

Use this skill whenever adding, editing, or reviewing a Python module in `src/connectome/` and its test suite in `tests/`.

## Proposal-to-Module & Layer Map

Check where the target module sits before writing any code:

- **Layer 0**: `types.py` (`Connectome`, `SimResult`, `PairedSimResult`)
- **Layer 1**: `data.py` (L1A), `wiring.py` (L1B)
- **Layer 2**: `sim.py` (L2A), `experiments.py` (L2B)
- **Layer 3**: `runner.py` (L3A), `spectral.py` (L3B)
- **Layer 4**: `aggregate.py` (L4A), `results.py` (L4B), `appendix.py` (L4C)
- **Layer 5**: `hypothesis.py` (L5A), `rl.py` (L5B)

## Procedure

1. **Enforce layer boundaries**:
   - Never import a module from a higher layer (e.g., Layer 1 must only import `connectome.types`; `sim.py` must not import `experiments.py`, `runner.py`, or `spectral.py`).
   - Never import anything from `reference/` or modify files inside `reference/`.
2. **Use frozen contracts only**:
   - Import `Connectome`, `SimResult`, `PairedSimResult` from `connectome.types`.
   - Treat all inputs as immutable; return new `Connectome` / `SimResult` / `PairedSimResult` instances or pure NumPy/SciPy/dict/DataFrame outputs.
3. **Keep modules minimal and plug-and-play**:
   - Target ~60–150 LOC for core modules with small, single-purpose functions and explicit `rng = np.random.default_rng(seed)` seeding.
   - Use clean registry dicts or uniform dispatch (e.g., `EXPERIMENTS` in `experiments.py`, mode dispatch in `wiring.py`) rather than giant `if/elif` monoliths.
   - Exclude all out-of-scope dependencies (no Vite, Three.js, WASM, MuJoCo, Node.js, JAX/OGBench).
4. **Write matching unit tests**:
   - Create or update `tests/test_<module>.py`.
   - Test with `make_synthetic_connectome` (or minimal synthetic arrays) so tests run deterministically in <2 s without raw MaleCNS data.
   - Verify exact mathematical/shape invariants, determinism across seeds, and immutability of input objects.
5. **Validate and commit atomically**:
   - Run targeted tests, full test suite, and LOC/import checks before committing.
   - Commit one module (or rung) per atomic commit: `feat(<module>): <concise summary>`.

## Validation Commands

```bash
python3 -m pytest -v tests/test_<module>.py
python3 -m pytest -v
wc -l src/connectome/<module>.py
grep -rn "reference" src/ tests/ || true
```
