# Connectome Modular Framework — Project Engineering & Verification Log

Chronological, factual record of every implementation stage/wave: design decisions, invariants verified, diagnostics/smoke runs, exact `pytest` outputs, and atomic commit hashes.

---

## Stage 0 (Wave 0): Layer 0 Contracts, Scaffolding, Skills & Specification Hardening

**Date:** 2026-12-11
**Commit range:** `190f89f`..`f0d0135` (8 commits on `master`)
**Scope:** Package scaffolding, frozen Layer 0 data contracts (`src/connectome/types.py`, `235 LOC`), contract test suite (`tests/test_types.py`, `448 LOC`), project rules (`AGENTS.md`), implementation roadmap (`IMPLEMENTATION_PLAN.md`, `PROGRESS.md`), and 4 workspace skills under `.agents/skills/`.

### Chronological Commit Log
1. **`190f89f`** — `chore: scaffold connectome package and frozen types`
   - Created `.gitignore`, `pyproject.toml` (configuring `src` layout with `pythonpath = ["src"]` and `testpaths = ["tests"]`), `src/connectome/__init__.py` (`5 LOC`), initial `src/connectome/types.py` (`45 LOC`), and initial `tests/test_types.py` (`93 LOC`, 4 baseline tests).
2. **`b994469`** — `chore(skills): add AGENTS.md and 4 workspace skills`
   - Added `AGENTS.md` (`43 LOC`) defining the 1-to-1 proposal-to-module map, frozen Layer 0 contracts, zero upward cross-layer imports, read-only `reference/` boundary, scientific invariants, and atomic commit gate.
   - Added `.agents/skills/{connectome-module,wiring-nulls,swarm-layer,hpc-sweep}/SKILL.md`.
3. **`8c23f4f`** — `docs: add implementation plan and wave progress tracker`
   - Added `IMPLEMENTATION_PLAN.md` (`266 LOC`) and `PROGRESS.md` (`78 LOC`) documenting the dependency DAG (Layers 0–5), module contracts, and `/swarm` wave execution protocol.
4. **`baf702d`** — `fix(types): enforce read-only payload ownership in frozen contracts`
   - Hardened `src/connectome/types.py` (+101/-3 lines) and `tests/test_types.py` (+199 lines) so constructor inputs (`W`, numpy arrays, metadata) cannot leak external alias mutations into frozen contracts.
5. **`f173a7b`** — `fix(skills): refine wiring-nulls invariants, Holm draw budget, and calibration`
   - Refined `.agents/skills/wiring-nulls/SKILL.md`, `AGENTS.md`, `IMPLEMENTATION_PLAN.md`, and `PROGRESS.md` to distinguish smoke budgets (`B = 4–20`) from inferential 5-rung Holm sweeps (`B >= 99`, `100` draws recommended since `1/101 < 0.05/5 = 0.01`), require multi-graph calibration across `M` independent structureless networks, and require equal-weight/margin-preserving checks on unequal-weight graphs for Rungs 3–5.
6. **`cc6ecae`** — `fix(types): harden frozen CSR, array, and metadata immutability`
   - Introduced `FrozenDict`, `FrozenCSRMatrix`, `_freeze_array`, `_freeze_meta`, and `_FrozenContract` in `src/connectome/types.py` (235 LOC total) and expanded `tests/test_types.py`:
     - Canonicalizes CSR matrices (`sum_duplicates()`, `sort_indices()`) before freezing into immutable `bytes`-backed read-only buffers.
     - Blocks all structural/in-place CSR mutations (`resize`, `eliminate_zeros`, `prune`, `setdiag`, `__setitem__`, `__iadd__`, `__isub__`, `__imul__`, `__itruediv__`, attribute sets/deletes).
     - Recursively freezes metadata (`dict` -> `FrozenDict`, `list`/`tuple` -> `tuple`, `set`/`frozenset` -> `frozenset`, `ndarray` -> read-only bytes-backed array, `csr_matrix` -> `FrozenCSRMatrix`) while preserving `pickle` roundtrips and JSON serializability of nested primitives.
7. **`40fb7b0`** — `fix(types): isolate array headers and support older SciPy constructors`
   - Added `_array_header` in `src/connectome/types.py` (+70/-13 lines across `types.py` and `test_types.py`) so read accesses on array attributes, CSR buffers (`data`, `indices`, `indptr`), and `meta` arrays return isolated array headers sharing only immutable `bytes`, preventing `.shape`/`.dtype` header mutation leaks, plus `maxprint` compatibility in `FrozenCSRMatrix.__init__` and `np.void` rejection in metadata.
8. **`f0d0135`** — `docs(wiring): define nested shuffles over eligible edge positions`
   - Clarified Rung 1 and Rung 2 definitions across `AGENTS.md`, `IMPLEMENTATION_PLAN.md`, and `.agents/skills/wiring-nulls/SKILL.md`: Rung 1 shuffles signed weights and occupied positions over distinct off-diagonal pairs while retaining native self-loops throughout, and Rung 2 applies the same shuffle within each presynaptic sign class.

### Design Choices & Invariants Verified
- **Immutable contracts**: `Connectome`, `SimResult`, and `PairedSimResult` are `@dataclass(frozen=True)` subclasses of `_FrozenContract`, guaranteeing `bytes`-backed non-writeable arrays (`setflags(write=True)` raises `ValueError`), canonical read-only `FrozenCSRMatrix` (`W`, `counts`), isolated array headers on attribute access, and pickle roundtrip preservation.
- **Layer 0 isolation**: `src/connectome/types.py` imports only Python stdlib (`dataclasses`, `typing`), `numpy`, and `scipy.sparse` (zero internal `connectome` or `reference/` imports).
- **Observability standard established**: Added Rule 6 in `AGENTS.md` requiring `logging.getLogger(__name__)` across `src/connectome/` and persistent stage/wave entries in `LOGS.md`.

### Verification (`python3 -m pytest -v`)
Command run at `f0d0135`:
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
collected 14 items

tests/test_types.py::test_connectome_defaults_and_immutability PASSED    [  7%]
tests/test_types.py::test_connectome_meta_default_is_independent PASSED  [ 14%]
tests/test_types.py::test_sim_result_defaults_and_immutability PASSED    [ 21%]
tests/test_types.py::test_paired_sim_result_instantiation_and_immutability PASSED [ 28%]
tests/test_types.py::test_constructor_alias_mutations_do_not_leak PASSED [ 35%]
tests/test_types.py::test_direct_payload_writes_and_setflags_raise PASSED [ 42%]
tests/test_types.py::test_frozen_csr_blocks_structural_edits_and_allows_reads PASSED [ 50%]
tests/test_types.py::test_noncanonical_csr_is_canonicalized_before_freezing PASSED [ 57%]
tests/test_types.py::test_object_dtype_and_metadata_freezing PASSED      [ 64%]
tests/test_types.py::test_pickle_roundtrip_preserves_frozen_csr_and_readonly_arrays PASSED [ 71%]
tests/test_types.py::test_array_headers_are_isolated[False] PASSED       [ 78%]
tests/test_types.py::test_array_headers_are_isolated[True] PASSED        [ 85%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[i4] PASSED [ 92%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[object] PASSED [100%]

============================== 14 passed in 0.20s ==============================
```

---

## Wave 1 (Layer 1: Data & Wiring)

**Date:** 2026-12-11
**Master commit range:** `cbd934d`..`5b97e43` (3 commits on `master`, cherry-picked after verifier review)
**Scope:**
- Layer 1A: `src/connectome/data.py` (`240 LOC`), `tests/test_data.py` (`259 LOC`)
- Layer 1B: `src/connectome/wiring.py` (`275 LOC`), `tests/test_wiring.py` (`338 LOC`)

### Chronological Commit Log (on `master`)
1. **`cbd934d`** — `feat(data): local connectome loader, mask loader, synthetic fixture`
   - Implemented `src/connectome/data.py` and `tests/test_data.py` (9 tests).
2. **`a6f2b37`** — `feat(wiring): implement rungs 1-5, Besag-Clifford draws, and lesions`
   - Implemented `src/connectome/wiring.py` (`REWIRING_MODES` registry + 6 public functions).
3. **`5b97e43`** — `test(wiring): verify 5-rung invariants and whole-wiring lesions`
   - Implemented `tests/test_wiring.py` (12 standalone unit tests).

### Implemented APIs & Edge Cases Handled
- **`src/connectome/data.py` (Layer 1A — imports only `Connectome` from `connectome.types`)**:
  - `load_connectome(edges_path, neurons_path, min_synapses=5, col_map=None)`: reads `.csv`, `.parquet`, and `.feather` tables; resolves flexible edge/neuron column names with explicit `col_map` overrides; validates unique `neuron_id` entries; filters `|weight| >= min_synapses`; drops and warns on edges referencing missing pre/post neuron IDs; handles optional `side` and `(x, y, z)` `coords` cleanly; signs weights via thresholded presynaptic `signs` (`+1` if `> 0.2`, `-1` if `< -0.2`, else `0`).
  - `load_binary_connectome(data_dir, min_synapses=5)`: reads MaleCNS flat binaries (`meta.json`, `neurons.bin`, `ntsign.bin`, `graph_w{minWeight}.bin`) with strict byte-length checks (`8 + N*33` for `neurons.bin`, `8 + (N+1)*4 + E*6` for `graph_w*.bin`), decodes `bodyIds`, `coords`, superclass regions, cell types, and sides (`U`/`L`/`R`/`M`), and filters edges by `min_synapses`.
  - `save_npz(conn, path)` / `load_npz(path)`: atomic `NamedTemporaryFile` + `os.replace` compressed `.npz` serialization preserving sparse `W`, optional `sides`/`coords`, and JSON-safe `meta` (`allow_pickle=False` on load).
  - `select_population(conn, pattern)` / `load_mask(path, conn)`: regex population matching (raises `ValueError` on invalid regex) and JSON mask loader supporting boolean lists, integer `bodyIds`, regex string lists, or spec dicts (`bodyIds`/`neuron_ids`, `cell_types`/`types`/`thrTyped`, `regions`/`superclasses`).
  - `make_synthetic_connectome(n_neurons=300, seed=0)`: deterministic 6-region (`OL`, `AL`, `MB`, `LH`, `CX`, `VNC`) structured toy connectome with `+1/-1/0` signs, pathway-biased unequal weights (`[5, 7, 10, 14, 20, 28]`), up to 4 native self-loops, `sides`, and 3D `coords`.
- **`src/connectome/wiring.py` (Layer 1B — imports only `Connectome` from `connectome.types`, standalone from `data.py`)**:
  - `rewire(conn, mode, seed=0, **kwargs)`: registry-dispatched `standard`, `rung1_full_shuffle`, `rung2_sign_shuffle`, `rung3_degree_strength_swap`, `rung4_region_swap`, and `rung5_spatial_swap` (raises `ValueError` on unknown mode).
    - Rung 1 & Rung 2 preserve native self-loops (`r == c`), sample distinct off-diagonal `(post, pre)` slots without replacement (with collision-free rejection sampling when `high > 2_000_000`), and permute signed off-diagonal weights globally (Rung 1) or within each presynaptic sign class (Rung 2).
    - Rungs 3–5 bucket off-diagonal edges by exact signed weight (Rung 3), `(weight, src_region, dst_region)` (Rung 4), or `(weight, src_region, dst_region)` + Euclidean distance `<= radius` (Rung 5, requiring `conn.coords` and defaulting `radius` to the 90th percentile—or max if 90th percentile is `0.0`—of native off-diagonal edge lengths). Swaps enforce distinct rows/cols, off-diagonal non-colliding targets, and reversible bucket updates, fixing singleton buckets and native edges outside `radius`.
  - `make_exchangeable_draws(conn, mode, n_draws, seed=0, **kwargs)`: Besag–Clifford exchangeable hub sampling (`hub = rewire(conn, mode, ...)` followed by `n_draws` independent draws from `hub`, pinning Rung 5's resolved `radius` across all draws when `radius is None`).
  - `apply_lesion(conn, mask, mode="outgoing")`: validates `(N,)` boolean `mask` and `mode in {"outgoing", "incoming", "both"}`, zeros masked edges on the full `Connectome`, eliminates zeros, and returns a new `Connectome`.
  - `make_matched_random_mask(conn, target_mask, seed=0)`: samples a disjoint `(N,)` boolean mask matching target count and `(region, total-degree quartile bin)` strata with graceful region-level and global fallbacks.
  - `wiring_fingerprint(conn)` & `wiring_diagnostics(orig, rewired)`: deterministic SHA-256 digest (`W.shape`, `W.data`, `W.indices`, `W.indptr`, `neuron_ids`, `signs`) and full structural/strength/multiset/region-pair/turnover summary.

### Runtime Logging Instruments
- Both `data.py` and `wiring.py` use `logger = logging.getLogger(__name__)`:
  - `data.py`: `INFO` logs for edge-filter counts (`kept / total`), `save_npz`/`load_npz` dimensions, and `_finalize` summaries (`N`, `nnz`, sign counts `+1/-1/0`); `WARNING` when dropping edges with missing pre/post IDs; `DEBUG` for resolved table columns, `select_population` match counts, and `load_mask` counts.
  - `wiring.py`: `INFO` logs for `rewire` (`mode`, `N`, `nnz`, `self_loops`, `swaps_accepted/swaps_attempted`, 12-char `fp`), `make_exchangeable_draws` (`hub_fp`), `apply_lesion` (`mode`, `neurons`, `edges_removed`, `nnz`, `fp`), and `make_matched_random_mask` (`count`, `seed`); `DEBUG` logs for sample shuffle edge counts and bucket swap diagnostics (`buckets`, `swappable`, `pairs`, `attempts`, `radius`).

### Invariants & Smoke Verification (Reported by `@wave1-verifier`)
- **Layer 1 & boundary check**: Both `data.py` and `wiring.py` import only `Connectome` from `connectome.types`; zero `reference/` edits or imports.
- **Synthetic Rungs 1–5 `wiring_diagnostics` on `make_synthetic_connectome(80, seed=0)`** (`N=80`, `nnz=635`, `self_loops=4`, `signs(+1/-1/0)=(50/22/8)`):
  - `standard`: `nnz=635`, `self_loops_preserved=True`, `max_in/out_deg_diff=0/0`, `max_in/out_str_diff=0.0/0.0`, `sign_multiset_preserved=True`, `region_pair_counts_preserved=True`, `edge_turnover_fraction=0.0`, `fp=2dab444788480a90eab2feb22bfcea82a5597d8aa64d834e0effb610cff51810`
  - `rung1_full_shuffle`: `nnz=635`, `self_loops_preserved=True`, `max_in/out_deg_diff=15/12`, `max_in/out_str_diff=245.0/298.0`, `sign_multiset_preserved=False`, `region_pair_counts_preserved=False`, `edge_turnover_fraction=0.9811`, `fp=adae2043e430101f86e09a70d577191621027022c560edcbae9c3f15d746d248`
  - `rung2_sign_shuffle`: `nnz=635`, `self_loops_preserved=True`, `max_in/out_deg_diff=14/9`, `max_in/out_str_diff=139.0/180.0`, `sign_multiset_preserved=True`, `region_pair_counts_preserved=False`, `edge_turnover_fraction=0.9717`, `fp=3b93ea841968bc66a31c673235100d295ef037a40104398ca35ce9cdadb84b42`
  - `rung3_degree_strength_swap`: `swaps=4286/6310`, `nnz=635`, `self_loops_preserved=True`, `max_in/out_deg_diff=0/0`, `max_in/out_str_diff=0.0/0.0`, `sign_multiset_preserved=True`, `region_pair_counts_preserved=False`, `edge_turnover_fraction=0.9228`, `fp=66759ea5f900b8a3d6f2b14d3730ceff1ac592ab6ac4987628b7659b5805f3c2`
  - `rung4_region_swap`: `swaps=2766/6310`, `nnz=635`, `self_loops_preserved=True`, `max_in/out_deg_diff=0/0`, `max_in/out_str_diff=0.0/0.0`, `sign_multiset_preserved=True`, `region_pair_counts_preserved=True`, `edge_turnover_fraction=0.4803`, `fp=cc34c091c282958014823800730c245ee60e0f2dac18c109307ea0df62dc6786`
  - `rung5_spatial_swap`: `swaps=2816/6310`, `nnz=635`, `self_loops_preserved=True`, `max_in/out_deg_diff=0/0`, `max_in/out_str_diff=0.0/0.0`, `sign_multiset_preserved=True`, `region_pair_counts_preserved=True`, `edge_turnover_fraction=0.4157`, `fp=a154a60ee006829b5c43cb55ffdbac479c2ba62bbb88db6ff7e8fda2130ca712`
- **MaleCNS read-only smoke check (`load_binary_connectome("reference/connectome-exploration/site/public/data", min_synapses=5)`)**:
  - Filtered edges: `6235682 / 10511038`
  - `N=165122`, `W.nnz=6206071`, `signs(+1/-1/0)=(105515/58170/1437)`
  - `^KCg` count: `1557`
  - `wiring_fingerprint`: `3b2110f0a6a52eb7f565211d79f62b8247a96b811596aa1001f18557d82877e8`

### Verification (`python3 -m pytest -v`)
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
collected 35 items

tests/test_data.py::test_load_connectome_formats_and_filtering[.csv] PASSED [  2%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.parquet] PASSED [  5%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.feather] PASSED [  8%]
tests/test_data.py::test_load_connectome_col_map_and_optional_omitted PASSED [ 11%]
tests/test_data.py::test_load_connectome_errors PASSED                   [ 14%]
tests/test_data.py::test_load_binary_connectome PASSED                   [ 17%]
tests/test_data.py::test_save_and_load_npz_roundtrip PASSED              [ 20%]
tests/test_data.py::test_select_population_and_load_mask PASSED          [ 22%]
tests/test_data.py::test_make_synthetic_connectome_structure_and_determinism PASSED [ 25%]
tests/test_types.py (14 tests) PASSED                                    [ 28%..65%]
tests/test_wiring.py::test_layer1_boundary_and_no_reference_imports PASSED [ 68%]
tests/test_wiring.py::test_standard_mode_and_immutability PASSED         [ 71%]
tests/test_wiring.py::test_unknown_mode_raises PASSED                    [ 74%]
tests/test_wiring.py::test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops PASSED [ 77%]
tests/test_wiring.py::test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots PASSED [ 80%]
tests/test_wiring.py::test_rung3_degree_strength_swap_preserves_unequal_weight_margins PASSED [ 82%]
tests/test_wiring.py::test_rung4_region_swap_preserves_region_pairs_and_rung3 PASSED [ 85%]
tests/test_wiring.py::test_rung5_spatial_swap_requires_coords_and_enforces_radius PASSED [ 88%]
tests/test_wiring.py::test_exchangeable_draws_determinism_and_non_degeneracy PASSED [ 91%]
tests/test_wiring.py::test_apply_lesion_modes_and_whole_wiring_first_order PASSED [ 94%]
tests/test_wiring.py::test_make_matched_random_mask_stratification_and_fallback PASSED [ 97%]
tests/test_wiring.py::test_logging_and_diagnostics_keys PASSED           [100%]

============================== 35 passed in 0.69s ==============================
```

