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

---

## Wave 1 Review Hardening

**Date:** 2026-12-11
**Master commit range:** `fbca797`..`076e744` (3 hardening commits on `master`, base `f281013`)
**Updated Wave 1 file sizes:** `src/connectome/types.py` (`236 LOC`), `tests/test_types.py` (`525 LOC`), `src/connectome/data.py` (`350 LOC`), `tests/test_data.py` (`364 LOC`), `src/connectome/wiring.py` (`370 LOC`), `tests/test_wiring.py` (`533 LOC`)

### Chronological Commit Log (on `master`)
1. **`fbca797`** — `fix(types): eliminate stored zeros and declare pyarrow dependency` (cherry-picked from `2782618`)
   - **Fix 1 (Stored zeros in `FrozenCSRMatrix`)**: Added `super().eliminate_zeros()` after `super().sum_duplicates()` in `FrozenCSRMatrix.__init__` (`src/connectome/types.py`) so explicit zero entries and cancelling duplicate entries cannot linger in `W.data`/`W.nnz`.
   - **Fix 2 (`pyarrow` dependency)**: Declared `"pyarrow"` in `pyproject.toml` `dependencies` for Parquet/Feather table loading in `load_connectome`.
   - Added `test_frozen_csr_eliminates_explicit_zeros_and_cancelling_duplicates` in `tests/test_types.py` (15 tests total).
2. **`44ae27d`** — `fix(data): match thrTyped full strings and preserve meta types in npz` (cherry-picked from `4595243`)
   - **Fix 3 (`thrTyped` whole-string matching)**: Added `_match_thr_typed` in `src/connectome/data.py` for `"thrTyped"` selectors in `load_mask` (exact string match or anchored `^(?:...)$` fullmatch so `"T4.*"` matches `"T4a"` and excludes `"LT41"`/`"aDT4"`, while keeping `select_population` on `re.search`).
   - **Fix 4 (Type-preserving NPZ metadata round-trip)**: Replaced `_json_safe` with `_encode_meta` / `_decode_meta` in `save_npz` / `load_npz` (`allow_pickle=False`) using tagged JSON descriptors (`_META_TAG = "__meta_type__"`), base64 for `bytes`, and reserved `__meta_arr_*` / `__meta_csr_*` entries to round-trip `dict`/`FrozenDict` (including non-str keys), `tuple`, `frozenset`, `np.ndarray` (preserving exact dtype & shape), `csr_matrix`/`FrozenCSRMatrix`, `bytes`, `np.generic`, and JSON scalars, raising `TypeError` on unsupported values (such as `np.void` or non-string object arrays).
   - Added `test_load_mask_thr_typed_matches_whole_cell_type` and `test_save_and_load_npz_preserves_metadata_types` in `tests/test_data.py` (11 tests total).
3. **`076e744`** — `fix(wiring): handle NaN coords, exchangeable Rung 5 radius, chunked swaps, and control diagnostics` (cherry-picked from `8991136`)
   - **Fix 5 (Missing/NaN soma coordinates in Rung 5)**: Updated `_resolve_spatial` and `_bucket_swap_step` in `src/connectome/wiring.py` to compute `valid_dist = np.isfinite(dists)`, derive `radius=None` solely over `dists[valid_dist]` (logging a `WARNING`, setting `radius=0.0`, and keeping all edges fixed if no edge has finite endpoints), keep non-finite edges fixed (`native_ok = valid_dist & (dists <= r_lim)`), and reject non-finite coordinates/distances in `in_r`.
   - **Fix 6 (Graph-independent radius for exchangeable Rung 5 draws)**: Updated `make_exchangeable_draws` to raise `ValueError` when `mode == "rung5_spatial_swap"` and `radius` is omitted/`None`, avoiding data-dependent radius derivation that breaks exchangeability (while retaining `rewire(..., radius=None)` for single exploratory runs).
   - **Fix 7 (Nonzero degrees, ordered fallback & mismatch surfacing in `make_matched_random_mask`)**: Computed neuron degrees from nonzero entries (`coo.data != 0`), implemented ordered fallback—(a) nearest `degree_bin` in same region, (b) exact/nearest `degree_bin` across other regions, (c) global remaining—added `strict: bool = False` and `return_info: bool = False` (`exact_matches`, `region_mismatches`, `degree_bin_mismatches`, `max_bin_distance`), and emitted `WARNING` logs on any fallback mismatch.
   - **Fix 8 (Bounded swap proposal memory & nonzero degrees in `wiring_diagnostics`)**: Generated bucket choices in `_bucket_swap_step` in bounded `_SWAP_CHUNK_SIZE = 65536` chunks rather than allocating an `n_attempts`-length array at once, and computed `max_in_degree_diff` / `max_out_degree_diff` in `wiring_diagnostics` from nonzero entries (`nzo`/`nzr`).
   - **Fix 9 (Empty-graph turnover)**: Returned `edge_turnover_fraction = 0.0` in `wiring_diagnostics` when both `eo` and `er` are empty.
   - Updated `test_exchangeable_draws_determinism_and_non_degeneracy` and added `test_rung5_spatial_swap_partial_and_all_nonfinite_coords`, `test_matched_random_mask_nearest_bin_strict_and_info`, `test_explicit_zero_degree_handling_and_chunked_swaps`, and `test_empty_wiring_diagnostics_zero_turnover` in `tests/test_wiring.py` (16 tests total).

### MaleCNS Live Verification (Reported by `@wave1-fix-verifier` on `076e744`)
- **Dataset (`reference/connectome-exploration/site/public/data`, `min_synapses=5`)**: `N=165122`, `nnz=6206071`, `coords_shape=(165122, 3)`, `nan_coords=25098`.
- **`oa_targets.json` mask**: `selected=15059`, `LT41_or_aDT4_selected=False`, `T4a_selected=True`.
- **Rung 5 spatial swap (`rewire(conn, "rung5_spatial_swap", seed=1, n_swaps=1000)`)**: succeeded cleanly despite `25098` NaN coords with `radius=34358.386953`, `swaps_attempted=1000`, `swaps_accepted=528`; `wiring_diagnostics(conn, r5)` verified `max_in_degree_diff=0`, `max_out_degree_diff=0`, `max_in_strength_diff=0.0`, `max_out_strength_diff=0.0`, `region_pair_counts_preserved=True`, `self_loops_preserved=True`, `sign_multiset_preserved=True`, `edge_turnover_fraction=0.0001701559650220119`.
- **`/tmp` NPZ metadata round-trip (`save_npz` / `load_npz` on MaleCNS `N=165122, nnz=6206071`)**: preserved `np.ndarray` (`float32`), `bytes`, `frozenset`, and `FrozenCSRMatrix` (`float32`) metadata.

### Verification (`python3 -m pytest -v`)
Command run on `master` (`076e744`):
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
cachedir: .pytest_cache
rootdir: /Users/anirudhraghav/Desktop/Personal-projects/connectome
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, hydra-core-1.3.8, langsmith-0.14.12
collecting ... 
collected 42 items

tests/test_data.py::test_load_connectome_formats_and_filtering[.csv] PASSED [  2%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.parquet] PASSED [  4%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.feather] PASSED [  7%]
tests/test_data.py::test_load_connectome_col_map_and_optional_omitted PASSED [  9%]
tests/test_data.py::test_load_connectome_errors PASSED                   [ 11%]
tests/test_data.py::test_load_binary_connectome PASSED                   [ 14%]
tests/test_data.py::test_save_and_load_npz_roundtrip PASSED              [ 16%]
tests/test_data.py::test_select_population_and_load_mask PASSED          [ 19%]
tests/test_data.py::test_make_synthetic_connectome_structure_and_determinism PASSED [ 21%]
tests/test_data.py::test_load_mask_thr_typed_matches_whole_cell_type PASSED [ 23%]
tests/test_data.py::test_save_and_load_npz_preserves_metadata_types PASSED [ 26%]
tests/test_types.py::test_connectome_defaults_and_immutability PASSED    [ 28%]
tests/test_types.py::test_connectome_meta_default_is_independent PASSED  [ 30%]
tests/test_types.py::test_sim_result_defaults_and_immutability PASSED    [ 33%]
tests/test_types.py::test_paired_sim_result_instantiation_and_immutability PASSED [ 35%]
tests/test_types.py::test_constructor_alias_mutations_do_not_leak PASSED [ 38%]
tests/test_types.py::test_direct_payload_writes_and_setflags_raise PASSED [ 40%]
tests/test_types.py::test_frozen_csr_blocks_structural_edits_and_allows_reads PASSED [ 42%]
tests/test_types.py::test_noncanonical_csr_is_canonicalized_before_freezing PASSED [ 45%]
tests/test_types.py::test_frozen_csr_eliminates_explicit_zeros_and_cancelling_duplicates PASSED [ 47%]
tests/test_types.py::test_object_dtype_and_metadata_freezing PASSED      [ 50%]
tests/test_types.py::test_pickle_roundtrip_preserves_frozen_csr_and_readonly_arrays PASSED [ 52%]
tests/test_types.py::test_array_headers_are_isolated[False] PASSED       [ 54%]
tests/test_types.py::test_array_headers_are_isolated[True] PASSED        [ 57%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[i4] PASSED [ 59%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[object] PASSED [ 61%]
tests/test_wiring.py::test_layer1_boundary_and_no_reference_imports PASSED [ 64%]
tests/test_wiring.py::test_standard_mode_and_immutability PASSED         [ 66%]
tests/test_wiring.py::test_unknown_mode_raises PASSED                    [ 69%]
tests/test_wiring.py::test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops PASSED [ 71%]
tests/test_wiring.py::test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots PASSED [ 73%]
tests/test_wiring.py::test_rung3_degree_strength_swap_preserves_unequal_weight_margins PASSED [ 76%]
tests/test_wiring.py::test_rung4_region_swap_preserves_region_pairs_and_rung3 PASSED [ 78%]
tests/test_wiring.py::test_rung5_spatial_swap_requires_coords_and_enforces_radius PASSED [ 80%]
tests/test_wiring.py::test_exchangeable_draws_determinism_and_non_degeneracy PASSED [ 83%]
tests/test_wiring.py::test_apply_lesion_modes_and_whole_wiring_first_order PASSED [ 85%]
tests/test_wiring.py::test_make_matched_random_mask_stratification_and_fallback PASSED [ 88%]
tests/test_wiring.py::test_logging_and_diagnostics_keys PASSED           [ 90%]
tests/test_wiring.py::test_rung5_spatial_swap_partial_and_all_nonfinite_coords PASSED [ 92%]
tests/test_wiring.py::test_matched_random_mask_nearest_bin_strict_and_info PASSED [ 95%]
tests/test_wiring.py::test_explicit_zero_degree_handling_and_chunked_swaps PASSED [ 97%]
tests/test_wiring.py::test_empty_wiring_diagnostics_zero_turnover PASSED [100%]

============================== 42 passed in 0.82s ==============================
```

### Follow-up Sub-entry: `data.py` v2 Metadata & `thrTyped` Fixes (`785f430`)
- **Commit:** **`785f430`** — `fix(data): version npz metadata, fix thrTyped regex/validation, preserve np.bytes_` (cherry-picked from `c3bfc66`; updated `src/connectome/data.py` to `358 LOC` and `tests/test_data.py` to `427 LOC`)
- **4 Fixes Verified:**
  1. **NPZ metadata format versioning (`save_npz` / `load_npz`)**: `save_npz` writes `meta_format_version = np.array(2, dtype=np.int32)`; `load_npz` defaults missing `meta_format_version` to `1` and decodes v1 `meta_json` as plain JSON without `_decode_meta`, decodes v2 with `_decode_meta`, and raises `ValueError` on unsupported versions.
  2. **Unwrapped `thrTyped` regex compilation (`_match_thr_typed`)**: replaced `re.compile(f"^(?:{pat})$")` with `re.compile(pat)` while retaining `rx.fullmatch(ct_s)` so inline global flags such as `(?i)dnp01` work without breaking whole-string matching.
  3. **Container validation before emptiness check (`_match_thr_typed` / `load_mask`)**: moved `isinstance(patterns, (list, tuple))` before `if not patterns:` and passed `as_list(v)` directly in `load_mask` so malformed selectors (`False`, `0`, `{}`, `None`) raise `ValueError` while `[]` still returns an all-False mask.
  4. **NumPy byte scalar preservation (`_encode_meta`)**: checked `np.void` and `np.generic` before `isinstance(val, bytes)` so `np.bytes_` encodes as `"np_scalar"` and round-trips with `type(...) is np.bytes_` while Python `bytes` remains `bytes`.
- **Boundary & Test Coverage**: Confirmed `src/connectome/data.py` imports only `Connectome` from `connectome.types` (zero `reference/` or upward-layer imports), and added coverage in `tests/test_data.py` (`test_load_mask_thr_typed_matches_whole_cell_type`, `test_save_and_load_npz_preserves_metadata_types`, and `test_npz_meta_format_versioning`; `12` tests in `test_data.py`).
- **Verification (`python3 -m pytest -v` on `785f430`):**
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
cachedir: .pytest_cache
rootdir: /Users/anirudhraghav/Desktop/Personal-projects/connectome
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, hydra-core-1.3.8, langsmith-0.14.12
collecting ... 
collecting 12 items                                                            
collected 43 items                                                             

tests/test_data.py::test_load_connectome_formats_and_filtering[.csv] PASSED [  2%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.parquet] PASSED [  4%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.feather] PASSED [  6%]
tests/test_data.py::test_load_connectome_col_map_and_optional_omitted PASSED [  9%]
tests/test_data.py::test_load_connectome_errors PASSED                   [ 11%]
tests/test_data.py::test_load_binary_connectome PASSED                   [ 13%]
tests/test_data.py::test_save_and_load_npz_roundtrip PASSED              [ 16%]
tests/test_data.py::test_select_population_and_load_mask PASSED          [ 18%]
tests/test_data.py::test_make_synthetic_connectome_structure_and_determinism PASSED [ 20%]
tests/test_data.py::test_load_mask_thr_typed_matches_whole_cell_type PASSED [ 23%]
tests/test_data.py::test_save_and_load_npz_preserves_metadata_types PASSED [ 25%]
tests/test_data.py::test_npz_meta_format_versioning PASSED               [ 27%]
tests/test_types.py (15 tests) PASSED                                    [ 30%..62%]
tests/test_wiring.py (16 tests) PASSED                                   [ 65%..100%]

============================== 43 passed in 1.05s ==============================
```

---

## Wave 2 (Layer 2: CPU Sparse LIF Engine & 3 Paired Experiments)

**Date:** 2026-12-11
**Master commit range:** `1d7fa7b`..`a0dbfe3` (2 commits on `master`, cherry-picked after verifier review)
**Scope:**
- Layer 2A: `src/connectome/sim.py` (`211 LOC`), `tests/test_sim.py` (`270 LOC`)
- Layer 2B: `src/connectome/experiments.py` (`175 LOC`), `tests/test_experiments.py` (`187 LOC`)
- Total Wave 2 delta: `843 LOC`

### Chronological Commit Log (on `master`)
1. **`1d7fa7b`** — `feat(sim): minimal CPU sparse LIF engine and rush-hour guard` (cherry-picked from `c6b559f`)
   - Implemented `src/connectome/sim.py` (`SimConfig`, `simulate`, `rush_hour_check`) and `tests/test_sim.py` (9 unit tests).
2. **`a0dbfe3`** — `feat(experiments): paired looming, vinegar (gamma KC), female fly` (cherry-picked from `92edfea`)
   - Implemented `src/connectome/experiments.py` (`ExperimentSpec`, `EXPERIMENTS`, `register_experiment`, `run_experiment`, `check_calibration_gate`) and `tests/test_experiments.py` (6 unit tests).

### Implemented APIs & Edge Cases Handled
- **`src/connectome/sim.py` (Layer 2A — imports only `Connectome`, `SimResult` from `connectome.types`)**:
  - `SimConfig`: frozen dataclass specifying time-step (`dt_ms=0.5`, `bin_ms=50.0`, `duration_ms=1000.0`, `onset_ms=250.0`), LIF membrane/synapse/adaptation constants (`tau_mem_ms=20.0`, `tau_syn_ms=5.0`, `v_rest=-52.0`, `v_reset=-52.0`, `v_thresh=-45.0`, `t_ref_ms=2.0`, `adapt_inc=0.0`, `tau_adapt_ms=100.0`), and drive/background parameters (`w_scale=0.25`, `inh_gain=1.0`, `bg_rate_hz=10.0`, `bg_amp=2.0`, `noise_std=0.5`). `__post_init__` validates finiteness of all parameters, strict positivity (`> 0`) of time constants and step/bin/duration sizes, non-negativity (`>= 0`) of `t_ref_ms`, `inh_gain`, `bg_rate_hz`, `noise_std`, `0.0 <= onset_ms < duration_ms`, and `v_thresh > v_rest`.
  - `simulate(conn, drive_fn=None, cfg=None, seed=0, rhythm_drive=None)`: deterministic CPU vectorized sparse LIF integrator driven by `np.random.default_rng(seed)` with exactly one sparse SpMV per time step (`conn.W @ (spk if inh_mult is None else spk * inh_mult)`). Validates `conn.W.shape == (N, N)` and `len(conn.signs) == N`; validates `drive_fn` and `rhythm_drive` outputs as finite `(N,)` arrays via `_eval_drive`; scales negative-sign presynaptic outputs by `inh_gain`; clamps refractory periods (`ref_steps`); tracks spike-frequency adaptation; handles `N == 0` empty connectomes cleanly; bins all steps into an `int32` CSR `counts` matrix of shape `(n_bins, N)`; and reports post-onset firing rates (`rates_hz` in `float32`, `stim_spikes / stim_dur_s`).
  - `rush_hour_check(sim_res, baseline_res, min_ratio=0.25, max_ratio=2.5, conn=None, min_active_frac=0.01, max_mean_rate_hz=200.0)`: Step 3 firing guard catching silent/collapsed or runaway/seizure networks. Validates matching shapes and non-empty finite rates, checks global `mean_rate_hz <= max_mean_rate_hz`, `active_frac >= min_active_frac`, and `min_ratio <= rate_ratio <= max_ratio`, and—when `conn` is supplied—computes per-region `region_ratios` and `region_rates_hz` and flags `region_blowup` or `region_collapse`.
- **`src/connectome/experiments.py` (Layer 2B — imports only `connectome.types`, `connectome.data`, `connectome.sim`)**:
  - `ExperimentSpec`, `EXPERIMENTS` registry, and `register_experiment(spec)`: validates non-empty `name`/`input_pattern`/`readout_pattern`, finite `drive_amp`/`mod_amp`/`ramp_start`, and `ramp_start in [0, 1]`. Pre-registers:
    - `looming_threat`: ramping visual threat drive (`drive_amp=8.5`, `ramp=True`, `ramp_start=0.3`) onto `^LPLC2$`, readout `^DN_escape$|^DNp01$`.
    - `vinegar`: bilateral olfactory drive (`drive_amp=5.0`) onto `^ORN_vinegar$|^ORN_(?:DM1|VA2)$`, readout `^KCg(?:-|$)|^MBON` (targeting γ Kenyon cells and MBONs).
    - `female_fly`: courtship target drive (`drive_amp=6.5`) onto `^LC10a$` plus optional arousal drive (`mod_amp=3.0`) onto `^pC1_`, readout `^DN_approach$|^DNa02$|^pIP10$`.
  - `run_experiment(conn, name, seed=0, sim_cfg=None, rhythm_drive=None, **kwargs)`: validates registered `name` and supported kwargs (`require_inputs`, `drive_amp`, `mod_amp`), defaults to `DEFAULT_SIM_CFG = SimConfig(bg_rate_hz=25.0, bg_amp=4.5, noise_std=1.0, w_scale=0.15, inh_gain=1.1)`, selects input/mod/readout populations via `select_population`, warns if `n_input == 0` (raising `ValueError` when `require_inputs=True`), runs paired `stimulus` and `blank` (`drive_fn=None`) simulations with identical `seed`, `cfg`, and `rhythm_drive`, and returns `PairedSimResult` with `delta_rates_hz = (stimulus.rates_hz - blank.rates_hz).astype(np.float32)`.
  - `check_calibration_gate(paired_results, min_delta_hz=1.0, conn=None, readout_pattern=None)`: accepts a `PairedSimResult`, `Sequence`, or `Mapping`; computes per-experiment mean evoked `delta_rates_hz` on `select_population(conn, pat)` when `conn` is supplied (or over positive responsive neurons / max delta when `conn is None`); handles empty or non-finite inputs cleanly; and returns `{"passed", "min_delta_hz", "min_observed_delta_hz", "per_experiment"}`.

### Runtime Logging Instruments
- Both modules emit structured logs via `logger = logging.getLogger(__name__)`:
  - `sim.py`: `INFO` logs in `simulate` (`N`, `steps`, `bins`, `total_spikes`, `mean_rate_hz`, `max_rate_hz`, `elapsed_ms`) and `rush_hour_check` (`passed`, `reason`, `mean`, `base`, `ratio`, `active`); `DEBUG` logs in `_flush_bin` (`bin`, `spikes`, `active`) and per-region `rush_hour_check` summaries (`ratios`, `rates`).
  - `experiments.py`: `INFO` logs in `run_experiment` (`experiment`, `seed`, `n_input`, `n_readout`, `stim_mean_hz`, `blank_mean_hz`, `delta_mean_hz`, `readout_delta_hz`) and `check_calibration_gate` (`passed`, `min_delta_hz`, `min_observed_delta_hz`, `per_experiment`); `WARNING` on zero matched input/readout neurons or empty `paired_results`; `DEBUG` on `register_experiment`.

### Boundary Checks & Smoke Metrics (Reported by `@wave2-verifier`)
- **Layer boundaries**: `src/connectome/sim.py` imports only `connectome.types`; `src/connectome/experiments.py` imports only `connectome.types`, `connectome.data`, `connectome.sim`; zero `reference/` imports or edits.
- **3-experiment smoke metrics on `make_synthetic_connectome(150, seed=0)` (`seed=0`)**:
  - `looming_threat`: `n_in=9`, `n_out=8`, `stim_mean=14.756Hz`, `blank_mean=12.596Hz`, `input_delta=24.889Hz`, `readout_delta=1.833Hz`, `rush_hour_passed=True`, `ratio=1.171`, `active_frac=1.000`
  - `vinegar`: `n_in=9`, `n_out=33`, `stim_mean=14.756Hz`, `blank_mean=12.596Hz`, `input_delta=21.333Hz`, `readout_delta=1.859Hz`, `vinegar_kcg_delta=1.653Hz` (`n_kcg=25`), `rush_hour_passed=True`, `ratio=1.171`, `active_frac=1.000`
  - `female_fly`: `n_in=9`, `n_out=8`, `stim_mean=15.547Hz`, `blank_mean=12.596Hz`, `input_delta=24.593Hz`, `readout_delta=3.500Hz`, `rush_hour_passed=True`, `ratio=1.234`, `active_frac=1.000`
  - `check_calibration_gate(min_delta_hz=1.0, conn=conn)`: `passed=True`, `min_observed_delta_hz=1.8333335518836975`, `per_experiment={'looming_threat': 1.8333335518836975, 'vinegar': 1.8585859356504497, 'female_fly': 3.5}`

### Verification (`python3 -m pytest -v`)
Command run on `master` (`a0dbfe3`; verifier also observed `58 passed in 2.43s`):
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
cachedir: .pytest_cache
rootdir: /Users/anirudhraghav/Desktop/Personal-projects/connectome
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, hydra-core-1.3.8, langsmith-0.14.12
collecting ... 
collected 58 items                                                             

tests/test_data.py::test_load_connectome_formats_and_filtering[.csv] PASSED [  1%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.parquet] PASSED [  3%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.feather] PASSED [  5%]
tests/test_data.py::test_load_connectome_col_map_and_optional_omitted PASSED [  6%]
tests/test_data.py::test_load_connectome_errors PASSED                   [  8%]
tests/test_data.py::test_load_binary_connectome PASSED                   [ 10%]
tests/test_data.py::test_save_and_load_npz_roundtrip PASSED              [ 12%]
tests/test_data.py::test_select_population_and_load_mask PASSED          [ 13%]
tests/test_data.py::test_make_synthetic_connectome_structure_and_determinism PASSED [ 15%]
tests/test_data.py::test_load_mask_thr_typed_matches_whole_cell_type PASSED [ 17%]
tests/test_data.py::test_save_and_load_npz_preserves_metadata_types PASSED [ 18%]
tests/test_data.py::test_npz_meta_format_versioning PASSED               [ 20%]
tests/test_experiments.py::test_layer2b_boundary_and_no_reference_imports PASSED [ 22%]
tests/test_experiments.py::test_registry_register_and_unknown_errors PASSED [ 24%]
tests/test_experiments.py::test_determinism_paired_structure_and_rhythm_drive PASSED [ 25%]
tests/test_experiments.py::test_all_three_experiments_evoke_targets_readouts_and_pass_gates PASSED [ 27%]
tests/test_experiments.py::test_calibration_gate_failure_modes PASSED    [ 29%]
tests/test_experiments.py::test_zero_input_warning_require_inputs_and_logging PASSED [ 31%]
tests/test_sim.py::test_layer2a_boundary_and_no_reference_imports PASSED [ 32%]
tests/test_sim.py::test_determinism_seed_variation_and_immutability PASSED [ 34%]
tests/test_sim.py::test_excitatory_drive_and_rhythm_drive_increase_rates PASSED [ 36%]
tests/test_sim.py::test_inh_gain_suppresses_postsynaptic_target PASSED   [ 37%]
tests/test_sim.py::test_refractory_cap_and_adaptation PASSED             [ 39%]
tests/test_sim.py::test_counts_window_alignment_and_dtypes PASSED        [ 41%]
tests/test_sim.py::test_empty_connectome_and_validation_errors PASSED    [ 43%]
tests/test_sim.py::test_rush_hour_check_global_and_per_region PASSED     [ 44%]
tests/test_sim.py::test_logging_outputs PASSED                           [ 46%]
tests/test_types.py::test_connectome_defaults_and_immutability PASSED    [ 48%]
tests/test_types.py::test_connectome_meta_default_is_independent PASSED  [ 50%]
tests/test_types.py::test_sim_result_defaults_and_immutability PASSED    [ 51%]
tests/test_types.py::test_paired_sim_result_instantiation_and_immutability PASSED [ 53%]
tests/test_types.py::test_constructor_alias_mutations_do_not_leak PASSED [ 55%]
tests/test_types.py::test_direct_payload_writes_and_setflags_raise PASSED [ 56%]
tests/test_types.py::test_frozen_csr_blocks_structural_edits_and_allows_reads PASSED [ 58%]
tests/test_types.py::test_noncanonical_csr_is_canonicalized_before_freezing PASSED [ 60%]
tests/test_types.py::test_frozen_csr_eliminates_explicit_zeros_and_cancelling_duplicates PASSED [ 62%]
tests/test_types.py::test_object_dtype_and_metadata_freezing PASSED      [ 63%]
tests/test_types.py::test_pickle_roundtrip_preserves_frozen_csr_and_readonly_arrays PASSED [ 65%]
tests/test_types.py::test_array_headers_are_isolated[False] PASSED       [ 67%]
tests/test_types.py::test_array_headers_are_isolated[True] PASSED        [ 68%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[i4] PASSED [ 70%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[object] PASSED [ 72%]
tests/test_wiring.py::test_layer1_boundary_and_no_reference_imports PASSED [ 74%]
tests/test_wiring.py::test_standard_mode_and_immutability PASSED         [ 75%]
tests/test_wiring.py::test_unknown_mode_raises PASSED                    [ 77%]
tests/test_wiring.py::test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops PASSED [ 79%]
tests/test_wiring.py::test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots PASSED [ 81%]
tests/test_wiring.py::test_rung3_degree_strength_swap_preserves_unequal_weight_margins PASSED [ 82%]
tests/test_wiring.py::test_rung4_region_swap_preserves_region_pairs_and_rung3 PASSED [ 84%]
tests/test_wiring.py::test_rung5_spatial_swap_requires_coords_and_enforces_radius PASSED [ 86%]
tests/test_wiring.py::test_exchangeable_draws_determinism_and_non_degeneracy PASSED [ 87%]
tests/test_wiring.py::test_apply_lesion_modes_and_whole_wiring_first_order PASSED [ 89%]
tests/test_wiring.py::test_make_matched_random_mask_stratification_and_fallback PASSED [ 91%]
tests/test_wiring.py::test_logging_and_diagnostics_keys PASSED           [ 93%]
tests/test_wiring.py::test_rung5_spatial_swap_partial_and_all_nonfinite_coords PASSED [ 94%]
tests/test_wiring.py::test_matched_random_mask_nearest_bin_strict_and_info PASSED [ 96%]
tests/test_wiring.py::test_explicit_zero_degree_handling_and_chunked_swaps PASSED [ 98%]
tests/test_wiring.py::test_empty_wiring_diagnostics_zero_turnover PASSED [100%]

============================== 58 passed in 2.18s ==============================
```

---

## Wave 2 Review Hardening

**Date:** 2026-12-11
**Master commit range:** `4d65dd6`..`81ef220` (4 hardening commits on `master`, base `f090398`)
**Updated file sizes:** `src/connectome/sim.py` (`219 LOC`), `tests/test_sim.py` (`289 LOC`), `src/connectome/experiments.py` (`250 LOC`), `tests/test_experiments.py` (`256 LOC`), `src/connectome/data.py` (`392 LOC`), `tests/test_data.py` (`494 LOC`), `src/connectome/wiring.py` (`400 LOC`), `tests/test_wiring.py` (`597 LOC`)

### Chronological Commit Log (on `master`)
1. **`4d65dd6`** — `fix(sim): reject time grids without sampled stimulus steps` (cherry-picked from `250e408`)
   - **Fix 1 (Time-grid onset validation in `SimConfig`)**: Enforced `onset_step < n_steps` inside `SimConfig.__post_init__` (`src/connectome/sim.py`) instead of silently clamping `onset_step` to `n_steps - 1` in `simulate()`, so grids with no sampled stimulus step raise `ValueError`.
   - Added `test_time_grid_onset_step_validation` in `tests/test_sim.py` (`10` tests total).
2. **`0d39ed0`** — `fix(experiments): enforce readout calibration and run rush-hour guard` (cherry-picked from `449dbf6`)
   - **Fix 2 (Readout-specific calibration scoring)**: Recorded `readout_pattern`, `n_readout`, and `readout_delta_hz` (`0.0` when `n_readout == 0`, with warning log) in `stimulus.meta` inside `run_experiment`, and removed `_score_paired_result`'s fallback to `delta[delta > 0.0].mean()` when `conn` is `None` or `readout_pattern` matches zero neurons—requiring either `conn` (with registered/explicit `readout_pattern`) or recorded `readout_delta_hz` (raising `ValueError` if `readout_pattern` is given without `conn`).
   - **Fix 3 (Automatic Step 3 `rush_hour_check` in `run_experiment`)**: Added `_run_rush_hour_guard`, `baseline: SimResult | PairedSimResult | None = None`, and `enforce_rush_hour: bool = False` to `run_experiment`, recording `stimulus.meta["rush_hour"]` (`baseline_source` in `{"paired_baseline", "sim_baseline", "self_blank"}`, logging when a non-`standard` graph uses `self_blank`) and raising `RuntimeError` when `enforce_rush_hour=True` and the guard fails.
   - Updated `test_layer2b_boundary_and_no_reference_imports` and `test_calibration_gate_failure_modes`, and added `test_disconnected_circuit_fails_calibration_gate_with_and_without_conn` and `test_run_experiment_rush_hour_guard_and_enforcement` in `tests/test_experiments.py` (`8` tests total).
3. **`a40778d`** — `fix(data): detect intermediate unversioned typed-metadata npz caches` (cherry-picked from `4445b24`)
   - **Fix 4 (Intermediate `44ae27d` unversioned NPZ detection)**: Added `_is_intermediate_typed_meta(raw, archive_files)` in `src/connectome/data.py` so `load_npz` on unversioned (`version == 1`) archives detects `44ae27d`-era typed-metadata payloads (via reserved `__meta_arr_` / `__meta_csr_` keys or `_META_TAG` descriptors matching archive files/structural tags) and decodes them with `_decode_meta`, while continuing to load pre-`44ae27d` plain-JSON dicts (including literal `"__meta_type__": "experiment"`) as plain JSON.
   - Added `test_npz_intermediate_44ae27d_unversioned_typed_meta` in `tests/test_data.py` (`13` tests total).
4. **`81ef220`** — `fix(wiring): preserve hub tail bin and disjoint control guard in matched masks` (cherry-picked from `b9b6bd5`)
   - **Fix 5 (High-degree tail bin preservation)**: Extracted `_degree_bins(deg)` in `src/connectome/wiring.py` to fall back to unique degree values when `len(q) <= 2` and split distinct top values when `len(q) < 5`, keeping high-degree hubs separate from lower-degree leaves in `make_matched_random_mask`.
   - **Fix 6 (Disjoint matched-control guard & overlap reporting)**: Added `allow_overlap: bool = False` to `make_matched_random_mask`, raising `ValueError` by default when `k_target > int((~target).sum())`, gating target-pool fallback on `allow_overlap=True`, reporting `target_overlap` in `info`, and failing `strict=True` / warning whenever `target_overlap > 0`.
   - Updated `test_make_matched_random_mask_stratification_and_fallback` and `test_matched_random_mask_nearest_bin_strict_and_info`, and added `test_matched_random_mask_high_degree_tail_bin_preservation` in `tests/test_wiring.py` (`17` tests total).

### Boundary Checks
- Verified AST imports across all modules in `src/connectome/`:
  - `types.py`: `[]`
  - `data.py`: `['from connectome.types import Connectome']`
  - `wiring.py`: `['from connectome.types import Connectome']`
  - `sim.py`: `['from connectome.types import Connectome, SimResult']`
  - `experiments.py`: `['from connectome.data import select_population', 'from connectome.sim import SimConfig, rush_hour_check, simulate', 'from connectome.types import Connectome, PairedSimResult, SimResult']`
- Zero `reference/` edits or imports.

### Verification (`python3 -m pytest -v`)
Command run on `master` (`81ef220`):
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
cachedir: .pytest_cache
rootdir: /Users/anirudhraghav/Desktop/Personal-projects/connectome
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, hydra-core-1.3.8, langsmith-0.14.12
collecting ... 
collecting 13 items                                                            
collected 63 items                                                             

tests/test_data.py::test_load_connectome_formats_and_filtering[.csv] PASSED [  1%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.parquet] PASSED [  3%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.feather] PASSED [  4%]
tests/test_data.py::test_load_connectome_col_map_and_optional_omitted PASSED [  6%]
tests/test_data.py::test_load_connectome_errors PASSED                   [  7%]
tests/test_data.py::test_load_binary_connectome PASSED                   [  9%]
tests/test_data.py::test_save_and_load_npz_roundtrip PASSED              [ 11%]
tests/test_data.py::test_select_population_and_load_mask PASSED          [ 12%]
tests/test_data.py::test_make_synthetic_connectome_structure_and_determinism PASSED [ 14%]
tests/test_data.py::test_load_mask_thr_typed_matches_whole_cell_type PASSED [ 15%]
tests/test_data.py::test_save_and_load_npz_preserves_metadata_types PASSED [ 17%]
tests/test_data.py::test_npz_meta_format_versioning PASSED               [ 19%]
tests/test_data.py::test_npz_intermediate_44ae27d_unversioned_typed_meta PASSED [ 20%]
tests/test_experiments.py::test_layer2b_boundary_and_no_reference_imports PASSED [ 22%]
tests/test_experiments.py::test_registry_register_and_unknown_errors PASSED [ 23%]
tests/test_experiments.py::test_determinism_paired_structure_and_rhythm_drive PASSED [ 25%]
tests/test_experiments.py::test_all_three_experiments_evoke_targets_readouts_and_pass_gates PASSED [ 26%]
tests/test_experiments.py::test_calibration_gate_failure_modes PASSED    [ 28%]
tests/test_experiments.py::test_disconnected_circuit_fails_calibration_gate_with_and_without_conn PASSED [ 30%]
tests/test_experiments.py::test_run_experiment_rush_hour_guard_and_enforcement PASSED [ 31%]
tests/test_experiments.py::test_zero_input_warning_require_inputs_and_logging PASSED [ 33%]
tests/test_sim.py::test_layer2a_boundary_and_no_reference_imports PASSED [ 34%]
tests/test_sim.py::test_determinism_seed_variation_and_immutability PASSED [ 36%]
tests/test_sim.py::test_excitatory_drive_and_rhythm_drive_increase_rates PASSED [ 38%]
tests/test_sim.py::test_inh_gain_suppresses_postsynaptic_target PASSED   [ 39%]
tests/test_sim.py::test_refractory_cap_and_adaptation PASSED             [ 41%]
tests/test_sim.py::test_counts_window_alignment_and_dtypes PASSED        [ 42%]
tests/test_sim.py::test_empty_connectome_and_validation_errors PASSED    [ 44%]
tests/test_sim.py::test_time_grid_onset_step_validation PASSED           [ 46%]
tests/test_sim.py::test_rush_hour_check_global_and_per_region PASSED     [ 47%]
tests/test_sim.py::test_logging_outputs PASSED                           [ 49%]
tests/test_types.py::test_connectome_defaults_and_immutability PASSED    [ 50%]
tests/test_types.py::test_connectome_meta_default_is_independent PASSED  [ 52%]
tests/test_types.py::test_sim_result_defaults_and_immutability PASSED    [ 53%]
tests/test_types.py::test_paired_sim_result_instantiation_and_immutability PASSED [ 55%]
tests/test_types.py::test_constructor_alias_mutations_do_not_leak PASSED [ 57%]
tests/test_types.py::test_direct_payload_writes_and_setflags_raise PASSED [ 58%]
tests/test_types.py::test_frozen_csr_blocks_structural_edits_and_allows_reads PASSED [ 60%]
tests/test_types.py::test_noncanonical_csr_is_canonicalized_before_freezing PASSED [ 61%]
tests/test_types.py::test_frozen_csr_eliminates_explicit_zeros_and_cancelling_duplicates PASSED [ 63%]
tests/test_types.py::test_object_dtype_and_metadata_freezing PASSED      [ 65%]
tests/test_types.py::test_pickle_roundtrip_preserves_frozen_csr_and_readonly_arrays PASSED [ 66%]
tests/test_types.py::test_array_headers_are_isolated[False] PASSED       [ 68%]
tests/test_types.py::test_array_headers_are_isolated[True] PASSED        [ 69%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[i4] PASSED [ 71%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[object] PASSED [ 73%]
tests/test_wiring.py::test_layer1_boundary_and_no_reference_imports PASSED [ 74%]
tests/test_wiring.py::test_standard_mode_and_immutability PASSED         [ 76%]
tests/test_wiring.py::test_unknown_mode_raises PASSED                    [ 77%]
tests/test_wiring.py::test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops PASSED [ 79%]
tests/test_wiring.py::test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots PASSED [ 80%]
tests/test_wiring.py::test_rung3_degree_strength_swap_preserves_unequal_weight_margins PASSED [ 82%]
tests/test_wiring.py::test_rung4_region_swap_preserves_region_pairs_and_rung3 PASSED [ 84%]
tests/test_wiring.py::test_rung5_spatial_swap_requires_coords_and_enforces_radius PASSED [ 85%]
tests/test_wiring.py::test_exchangeable_draws_determinism_and_non_degeneracy PASSED [ 87%]
tests/test_wiring.py::test_apply_lesion_modes_and_whole_wiring_first_order PASSED [ 88%]
tests/test_wiring.py::test_make_matched_random_mask_stratification_and_fallback PASSED [ 90%]
tests/test_wiring.py::test_logging_and_diagnostics_keys PASSED           [ 92%]
tests/test_wiring.py::test_rung5_spatial_swap_partial_and_all_nonfinite_coords PASSED [ 93%]
tests/test_wiring.py::test_matched_random_mask_nearest_bin_strict_and_info PASSED [ 95%]
tests/test_wiring.py::test_matched_random_mask_high_degree_tail_bin_preservation PASSED [ 96%]
tests/test_wiring.py::test_explicit_zero_degree_handling_and_chunked_swaps PASSED [ 98%]
tests/test_wiring.py::test_empty_wiring_diagnostics_zero_turnover PASSED [100%]

============================== 63 passed in 2.95s ==============================
```


---

## Wave 2 Review Hardening (v3: Onset Predicate, Intact Shuffle Guard & Legacy Meta)

**Date:** 2026-12-11
**Master commit range:** `61bf3bc`..`90c77bc` (3 commits on `master`, base `75f57ee`)
**Updated file sizes:** `src/connectome/sim.py` (`225 LOC`), `tests/test_sim.py` (`326 LOC`), `src/connectome/experiments.py` (`267 LOC`), `tests/test_experiments.py` (`314 LOC`), `src/connectome/data.py` (`394 LOC`), `tests/test_data.py` (`551 LOC`)

### Chronological Commit Log (on `master`)
1. **`61bf3bc`** — `fix(sim): align onset step validation and counting with drive predicate` (cherry-picked from `3388e7b`)
   - Added `_step_grid(dt_ms, duration_ms, onset_ms)` in `src/connectome/sim.py` using `t_grid = np.arange(n_steps, dtype=np.float64) * dt_ms` and `stim_steps = int(np.count_nonzero(t_grid >= onset_ms))`.
   - `SimConfig.__post_init__` now rejects `stim_steps == 0`, and `simulate` uses `stim_dur_s = stim_steps * cfg.dt_ms / 1000.0` and `if t_ms >= cfg.onset_ms: stim_spikes += fired` so validation, `_build_drive_fn`, and spike counting share the exact `t_ms >= onset_ms` predicate even for non-binary floats (e.g. `dt_ms=0.3, onset_ms=0.9`).
   - Added `test_onset_boundary_consistency_with_float_dt` in `tests/test_sim.py` (`11` tests total).
2. **`4107a73`** — `fix(experiments): require intact baseline for shuffled rush-hour pass` (cherry-picked from `be74559`)
   - Updated `_run_rush_hour_guard` in `src/connectome/experiments.py`: when `baseline is None` and `conn.meta.get("mode") not in (None, "standard")`, returns `{"evaluated": False, "passed": False, "reason": "missing_intact_baseline", "baseline_source": "none_shuffled", "self_check": self_rh}` rather than letting shuffled stimulus-vs-blank pass.
   - Added `"evaluated": True` to `paired_baseline`, `sim_baseline`, and `self_blank` (intact `standard`/untagged) outcomes; `run_experiment(..., enforce_rush_hour=True)` raises `ValueError` when `not rh_outcome.get("evaluated", True)` and `RuntimeError` when evaluated and failed.
   - Updated `test_run_experiment_rush_hour_guard_and_enforcement` and added `test_shuffled_global_elevation_requires_intact_baseline` in `tests/test_experiments.py` (`9` tests total).
3. **`90c77bc`** — `fix(data): honor explicit v1 JSON and add meta_format override for inline legacy caches` (cherry-picked from `b3b9cb5`)
   - Added `meta_format: str = "auto"` (`"auto"`, `"plain"`, `"typed"`) to `load_npz` in `src/connectome/data.py`.
   - When `meta_format == "auto"`, explicit `meta_format_version=1` strictly loads `raw_meta` as plain JSON, while unversioned caches trigger `_is_intermediate_typed_meta` only when unambiguous `__meta_arr_*` / `__meta_csr_*` archive payload entries match descriptor keys (leaving inline-only tags like `"bytes"`/`"tuple"` as plain JSON unless `meta_format="typed"` is passed).
   - Updated `test_npz_intermediate_44ae27d_unversioned_typed_meta` and added `test_npz_meta_format_override_and_ambiguous_tags` in `tests/test_data.py` (`14` tests total).

### Boundary Checks
- Confirmed layer imports across `src/connectome/` via `git grep`: `data.py` and `wiring.py` import only `connectome.types`; `sim.py` imports only `connectome.types`; `experiments.py` imports only `connectome.types`, `connectome.data`, and `connectome.sim`; zero `reference/` edits or imports.

### Verification (`python3 -m pytest -v`)
Command run on `master` (`90c77bc`):
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
cachedir: .pytest_cache
rootdir: /Users/anirudhraghav/Desktop/Personal-projects/connectome
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, hydra-core-1.3.8, langsmith-0.14.12
collecting ... 
collecting 49 items                                                            
collected 66 items                                                             

tests/test_data.py::test_load_connectome_formats_and_filtering[.csv] PASSED [  1%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.parquet] PASSED [  3%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.feather] PASSED [  4%]
tests/test_data.py::test_load_connectome_col_map_and_optional_omitted PASSED [  6%]
tests/test_data.py::test_load_connectome_errors PASSED                   [  7%]
tests/test_data.py::test_load_binary_connectome PASSED                   [  9%]
tests/test_data.py::test_save_and_load_npz_roundtrip PASSED              [ 10%]
tests/test_data.py::test_select_population_and_load_mask PASSED          [ 12%]
tests/test_data.py::test_make_synthetic_connectome_structure_and_determinism PASSED [ 13%]
tests/test_data.py::test_load_mask_thr_typed_matches_whole_cell_type PASSED [ 15%]
tests/test_data.py::test_save_and_load_npz_preserves_metadata_types PASSED [ 16%]
tests/test_data.py::test_npz_meta_format_versioning PASSED               [ 18%]
tests/test_data.py::test_npz_intermediate_44ae27d_unversioned_typed_meta PASSED [ 19%]
tests/test_data.py::test_npz_meta_format_override_and_ambiguous_tags PASSED [ 21%]
tests/test_experiments.py::test_layer2b_boundary_and_no_reference_imports PASSED [ 22%]
tests/test_experiments.py::test_registry_register_and_unknown_errors PASSED [ 24%]
tests/test_experiments.py::test_determinism_paired_structure_and_rhythm_drive PASSED [ 25%]
tests/test_experiments.py::test_all_three_experiments_evoke_targets_readouts_and_pass_gates PASSED [ 27%]
tests/test_experiments.py::test_calibration_gate_failure_modes PASSED    [ 28%]
tests/test_experiments.py::test_disconnected_circuit_fails_calibration_gate_with_and_without_conn PASSED [ 30%]
tests/test_experiments.py::test_run_experiment_rush_hour_guard_and_enforcement PASSED [ 31%]
tests/test_experiments.py::test_shuffled_global_elevation_requires_intact_baseline PASSED [ 33%]
tests/test_experiments.py::test_zero_input_warning_require_inputs_and_logging PASSED [ 34%]
tests/test_sim.py::test_layer2a_boundary_and_no_reference_imports PASSED [ 36%]
tests/test_sim.py::test_determinism_seed_variation_and_immutability PASSED [ 37%]
tests/test_sim.py::test_excitatory_drive_and_rhythm_drive_increase_rates PASSED [ 39%]
tests/test_sim.py::test_inh_gain_suppresses_postsynaptic_target PASSED   [ 40%]
tests/test_sim.py::test_refractory_cap_and_adaptation PASSED             [ 42%]
tests/test_sim.py::test_counts_window_alignment_and_dtypes PASSED        [ 43%]
tests/test_sim.py::test_empty_connectome_and_validation_errors PASSED    [ 45%]
tests/test_sim.py::test_time_grid_onset_step_validation PASSED           [ 46%]
tests/test_sim.py::test_onset_boundary_consistency_with_float_dt PASSED  [ 48%]
tests/test_sim.py::test_rush_hour_check_global_and_per_region PASSED     [ 50%]
tests/test_sim.py::test_logging_outputs PASSED                           [ 51%]
tests/test_types.py::test_connectome_defaults_and_immutability PASSED    [ 53%]
tests/test_types.py::test_connectome_meta_default_is_independent PASSED  [ 54%]
tests/test_types.py::test_sim_result_defaults_and_immutability PASSED    [ 56%]
tests/test_types.py::test_paired_sim_result_instantiation_and_immutability PASSED [ 57%]
tests/test_types.py::test_constructor_alias_mutations_do_not_leak PASSED [ 59%]
tests/test_types.py::test_direct_payload_writes_and_setflags_raise PASSED [ 60%]
tests/test_types.py::test_frozen_csr_blocks_structural_edits_and_allows_reads PASSED [ 62%]
tests/test_types.py::test_noncanonical_csr_is_canonicalized_before_freezing PASSED [ 63%]
tests/test_types.py::test_frozen_csr_eliminates_explicit_zeros_and_cancelling_duplicates PASSED [ 65%]
tests/test_types.py::test_object_dtype_and_metadata_freezing PASSED      [ 66%]
tests/test_types.py::test_pickle_roundtrip_preserves_frozen_csr_and_readonly_arrays PASSED [ 68%]
tests/test_types.py::test_array_headers_are_isolated[False] PASSED       [ 69%]
tests/test_types.py::test_array_headers_are_isolated[True] PASSED        [ 71%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[i4] PASSED [ 72%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[object] PASSED [ 74%]
tests/test_wiring.py::test_layer1_boundary_and_no_reference_imports PASSED [ 75%]
tests/test_wiring.py::test_standard_mode_and_immutability PASSED         [ 77%]
tests/test_wiring.py::test_unknown_mode_raises PASSED                    [ 78%]
tests/test_wiring.py::test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops PASSED [ 80%]
tests/test_wiring.py::test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots PASSED [ 81%]
tests/test_wiring.py::test_rung3_degree_strength_swap_preserves_unequal_weight_margins PASSED [ 83%]
tests/test_wiring.py::test_rung4_region_swap_preserves_region_pairs_and_rung3 PASSED [ 84%]
tests/test_wiring.py::test_rung5_spatial_swap_requires_coords_and_enforces_radius PASSED [ 86%]
tests/test_wiring.py::test_exchangeable_draws_determinism_and_non_degeneracy PASSED [ 87%]
tests/test_wiring.py::test_apply_lesion_modes_and_whole_wiring_first_order PASSED [ 89%]
tests/test_wiring.py::test_make_matched_random_mask_stratification_and_fallback PASSED [ 90%]
tests/test_wiring.py::test_logging_and_diagnostics_keys PASSED           [ 92%]
tests/test_wiring.py::test_rung5_spatial_swap_partial_and_all_nonfinite_coords PASSED [ 93%]
tests/test_wiring.py::test_matched_random_mask_nearest_bin_strict_and_info PASSED [ 95%]
tests/test_wiring.py::test_matched_random_mask_high_degree_tail_bin_preservation PASSED [ 96%]
tests/test_wiring.py::test_explicit_zero_degree_handling_and_chunked_swaps PASSED [ 98%]
tests/test_wiring.py::test_empty_wiring_diagnostics_zero_turnover PASSED [100%]

============================== 66 passed in 2.88s ==============================
```


---

## Wave 3 (Layer 3: `10^x` Sweep Runner & ER / Spectral Theory)

**Date:** 2026-12-11
**Branch:** `feat/wave3-runner-spectral` (base `43ba741`; `master` untouched at `43ba741`)
**Commit range:** `2b22af0`..`16cf9c4` (2 commits on `feat/wave3-runner-spectral`, cherry-picked after verifier inspection)
**Scope:**
- Layer 3A: `src/connectome/runner.py` (`277 LOC`), `tests/test_runner.py` (`263 LOC`)
- Layer 3B: `src/connectome/spectral.py` (`229 LOC`), `tests/test_spectral.py` (`245 LOC`)
- Total Wave 3 delta: `1014 LOC`

### Chronological Commit Log (on `feat/wave3-runner-spectral`)
1. **`2b22af0`** — `feat(runner): 10^x CPU and NYU HPC Slurm-shardable sweep runner` (cherry-picked from `7c823f7`)
   - Implemented `src/connectome/runner.py` (`SweepConfig`, `SweepJob`, `iter_jobs`, `run_sweep`, `_derive_seed`, `_execute_job`, `_write_npz_atomic`, `_load_cached_job`) and `tests/test_runner.py` (`5` unit tests).
2. **`16cf9c4`** — `feat(spectral): ER baseline, eigenspectrum, PR, and MP edge` (cherry-picked from `401142e`)
   - Implemented `src/connectome/spectral.py` (`erdos_renyi_baseline`, `graph_spectrum`, `activation_spectrum`) and `tests/test_spectral.py` (`7` unit tests).

### Implemented APIs & Edge Cases Handled
- **`src/connectome/runner.py` (Layer 3A — imports only `connectome.types`, `connectome.wiring`, `connectome.sim`, `connectome.experiments`)**:
  - `SweepConfig` (`@dataclass(frozen=True)`): validates `rungs` (`REWIRING_MODES`), `experiments` (`EXPERIMENTS`), unique non-empty `lesions`, `n_draws >= 1`, `n_seeds >= 1`, `n_jobs >= 1`, `lesion_mode` in `{"outgoing", "incoming", "both"}`, optional `SimConfig`, freezes `lesion_masks` (read-only 1D `bool` arrays in `FrozenDict`) and `rewire_kwargs` (`FrozenDict`), and verifies all non-`"intact"` lesions are present in `lesion_masks`.
  - `SweepJob` (`@dataclass(frozen=True)`) & `iter_jobs(cfg, shard_id=0, num_shards=1)`: enumerates the deterministic Cartesian grid with 1-draw optimization (`(0,)` for `"standard"`, `range(cfg.n_draws)` for stochastic rungs), derives cross-process deterministic 31-bit seeds via `hashlib.sha256`, and partitions non-overlapping Slurm shards (`idx % num_shards == shard_id`).
  - `run_sweep(conn, cfg, shard_id=0, num_shards=1)`: enforces explicit `radius` for `rung5_spatial_swap` and `lesion_masks` length matching `N`; performs fingerprint-verified resume (`allow_pickle=False`, raising `ValueError` on stale `base_fingerprint` or `job_spec` mismatch when `not cfg.overwrite`); precomputes intact `"standard"` `PairedSimResult` baselines for every `(experiment, seed_idx)` so shuffled rungs always have an intact baseline for `rush_hour_check`; generates exchangeable wiring draws via `make_exchangeable_draws`; enforces `rewire -> apply_lesion -> run_experiment` inside top-level picklable `_execute_job` supporting `ProcessPoolExecutor` (`n_jobs > 1`); and writes `.npz` payloads atomically via `NamedTemporaryFile` + `os.replace`.
- **`src/connectome/spectral.py` (Layer 3B — imports only `Connectome`, `PairedSimResult`, `SimResult` from `connectome.types`)**:
  - `erdos_renyi_baseline(conn, seed=0)`: constructs a matched directed Erdős–Rényi `G(N, p)` connectome (`p = n_off / (N * (N - 1))`, zero diagonal, `Binomial(N*(N-1), p)` distinct off-diagonal positions, weights sampled from off-diagonal weight pool) returning a frozen `Connectome`.
  - `graph_spectrum(W, k=50, seed=0)`: accepts `Connectome`, sparse matrix, or dense 2D array; handles `N == 0`, `N == 1`, small matrices (`N <= max(64, k + 2)`) via dense `eigvals`/`svd`, and large sparse matrices via `scipy.sparse.linalg.eigs`/`svds` with ARPACK retry + dense fallback; computes `top_eigenvalues`, `top_singular_values`, `spectral_radius`, `spectral_norm`, `algebraic_connectivity` (symmetrized unsigned Laplacian `λ_2`, returning `0.0` for disconnected/trivial graphs), RMT baselines (`girko_radius`, `wigner_edge`, `er_mean_outlier`, `spectral_radius_vs_girko`), and `er_spectral_radius` when given a `Connectome`.
  - `activation_spectrum(X, held_out_X=None)`: accepts dense `(T, N)`, `SimResult`, or `PairedSimResult` (`stimulus - blank`); validates shape and finiteness; handles `T < 2`, `N == 0`, or zero-variance inputs cleanly; computes PCA eigenvalues via SVD, `explained_variance_ratio`, `participation_ratio`, Marchenko–Pastur `mp_sigma2`, `mp_bulk_edge`, `n_above_mp`, and optional `held_out_X` metrics (`held_out_variance_ratio`, `held_out_reconstruction_r2`, `held_out_spectrum_corr`).

### Runtime Logging Instruments
- `runner.py` (`logger = logging.getLogger(__name__)`): `DEBUG` on `iter_jobs` shard selection and resume skips; `INFO` on `run_sweep start` and `run_sweep done` (`total`, `completed`, `skipped`, `rush_hour_passed`, `elapsed_s`); `WARNING` on `rush_hour_check` failures.
- `spectral.py` (`logger = logging.getLogger(__name__)`): `INFO` in `erdos_renyi_baseline`, `graph_spectrum`, and `activation_spectrum`; `DEBUG` on ARPACK retries and trivial/zero-variance `activation_spectrum`; `WARNING` on ARPACK/eigsh dense fallbacks.

### Boundary Checks & Synthetic Smoke Diagnostics
- **Layer 3 boundaries**: `src/connectome/runner.py` imports only `connectome.experiments`, `connectome.sim`, `connectome.types`, `connectome.wiring` (no `spectral`, no Layers 4–5); `src/connectome/spectral.py` imports only `connectome.types` (no `runner`, no Layers 4–5); zero `reference/` edits or imports.
- **Synthetic smoke check on `make_synthetic_connectome(80, seed=0)`**:
  - `run_sweep` across `("standard", "rung1_full_shuffle", "rung3_degree_strength_swap")`, `n_draws=2`, `("looming_threat", "vinegar")`, `num_shards=2`, `n_jobs=2`: `shard0=5`, `shard1=5`, `total=10`, `disjoint=True`, `rush_hour_passed=4/10`.
  - `graph_spectrum(conn, k=20, seed=0)` + `activation_spectrum(run_experiment(conn, "looming_threat", seed=0))`: `rho=51.8294`, `sigma1=152.9019`, `alg_conn=8.9814`, `girko=44.6809`, `er_rho=50.3445`, `PR=1.7157`, `mp_edge=54.8811`, `n_above_mp=0`.

### Verification (`python3 -m pytest -v`)
Command run on `feat/wave3-runner-spectral` (`16cf9c4`):
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
cachedir: .pytest_cache
rootdir: /Users/anirudhraghav/Desktop/Personal-projects/connectome
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, hydra-core-1.3.8, langsmith-0.14.12
collecting ... 
collected 78 items                                                             

tests/test_data.py::test_load_connectome_formats_and_filtering[.csv] PASSED [  1%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.parquet] PASSED [  2%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.feather] PASSED [  3%]
tests/test_data.py::test_load_connectome_col_map_and_optional_omitted PASSED [  5%]
tests/test_data.py::test_load_connectome_errors PASSED                   [  6%]
tests/test_data.py::test_load_binary_connectome PASSED                   [  7%]
tests/test_data.py::test_save_and_load_npz_roundtrip PASSED              [  8%]
tests/test_data.py::test_select_population_and_load_mask PASSED          [ 10%]
tests/test_data.py::test_make_synthetic_connectome_structure_and_determinism PASSED [ 11%]
tests/test_data.py::test_load_mask_thr_typed_matches_whole_cell_type PASSED [ 12%]
tests/test_data.py::test_save_and_load_npz_preserves_metadata_types PASSED [ 14%]
tests/test_data.py::test_npz_meta_format_versioning PASSED               [ 15%]
tests/test_data.py::test_npz_intermediate_44ae27d_unversioned_typed_meta PASSED [ 16%]
tests/test_data.py::test_npz_meta_format_override_and_ambiguous_tags PASSED [ 17%]
tests/test_experiments.py::test_layer2b_boundary_and_no_reference_imports PASSED [ 19%]
tests/test_experiments.py::test_registry_register_and_unknown_errors PASSED [ 20%]
tests/test_experiments.py::test_determinism_paired_structure_and_rhythm_drive PASSED [ 21%]
tests/test_experiments.py::test_all_three_experiments_evoke_targets_readouts_and_pass_gates PASSED [ 23%]
tests/test_experiments.py::test_calibration_gate_failure_modes PASSED    [ 24%]
tests/test_experiments.py::test_disconnected_circuit_fails_calibration_gate_with_and_without_conn PASSED [ 25%]
tests/test_experiments.py::test_run_experiment_rush_hour_guard_and_enforcement PASSED [ 26%]
tests/test_experiments.py::test_shuffled_global_elevation_requires_intact_baseline PASSED [ 28%]
tests/test_experiments.py::test_zero_input_warning_require_inputs_and_logging PASSED [ 29%]
tests/test_runner.py::test_layer3a_boundary_and_no_reference_imports PASSED [ 30%]
tests/test_runner.py::test_sweep_config_validation_and_immutability PASSED [ 32%]
tests/test_runner.py::test_iter_jobs_sharding_coverage_and_cross_process_determinism PASSED [ 33%]
tests/test_runner.py::test_run_sweep_end_to_end_wiring_lesion_resume_and_parallel PASSED [ 34%]
tests/test_runner.py::test_run_sweep_rung5_radius_guard_sharding_and_warning_log PASSED [ 35%]
tests/test_sim.py::test_layer2a_boundary_and_no_reference_imports PASSED [ 37%]
tests/test_sim.py::test_determinism_seed_variation_and_immutability PASSED [ 38%]
tests/test_sim.py::test_excitatory_drive_and_rhythm_drive_increase_rates PASSED [ 39%]
tests/test_sim.py::test_inh_gain_suppresses_postsynaptic_target PASSED   [ 41%]
tests/test_sim.py::test_refractory_cap_and_adaptation PASSED             [ 42%]
tests/test_sim.py::test_counts_window_alignment_and_dtypes PASSED        [ 43%]
tests/test_sim.py::test_empty_connectome_and_validation_errors PASSED    [ 44%]
tests/test_sim.py::test_time_grid_onset_step_validation PASSED           [ 46%]
tests/test_sim.py::test_onset_boundary_consistency_with_float_dt PASSED  [ 47%]
tests/test_sim.py::test_rush_hour_check_global_and_per_region PASSED     [ 48%]
tests/test_sim.py::test_logging_outputs PASSED                           [ 50%]
tests/test_spectral.py::test_layer3b_boundary_and_no_reference_imports PASSED [ 51%]
tests/test_spectral.py::test_erdos_renyi_baseline_determinism_density_and_immutability PASSED [ 52%]
tests/test_spectral.py::test_graph_spectrum_edge_cases_disconnected_and_large_sparse PASSED [ 53%]
tests/test_spectral.py::test_graph_spectrum_arpack_fallback PASSED       [ 55%]
tests/test_spectral.py::test_graph_spectrum_girko_wigner_scaling PASSED  [ 56%]
tests/test_spectral.py::test_activation_spectrum_pr_mp_edge_sim_types_and_held_out PASSED [ 57%]
tests/test_spectral.py::test_logging_outputs PASSED                      [ 58%]
tests/test_types.py::test_connectome_defaults_and_immutability PASSED    [ 60%]
tests/test_types.py::test_connectome_meta_default_is_independent PASSED  [ 61%]
tests/test_types.py::test_sim_result_defaults_and_immutability PASSED    [ 62%]
tests/test_types.py::test_paired_sim_result_instantiation_and_immutability PASSED [ 64%]
tests/test_types.py::test_constructor_alias_mutations_do_not_leak PASSED [ 65%]
tests/test_types.py::test_direct_payload_writes_and_setflags_raise PASSED [ 66%]
tests/test_types.py::test_frozen_csr_blocks_structural_edits_and_allows_reads PASSED [ 67%]
tests/test_types.py::test_noncanonical_csr_is_canonicalized_before_freezing PASSED [ 69%]
tests/test_types.py::test_frozen_csr_eliminates_explicit_zeros_and_cancelling_duplicates PASSED [ 70%]
tests/test_types.py::test_object_dtype_and_metadata_freezing PASSED      [ 71%]
tests/test_types.py::test_pickle_roundtrip_preserves_frozen_csr_and_readonly_arrays PASSED [ 73%]
tests/test_types.py::test_array_headers_are_isolated[False] PASSED       [ 74%]
tests/test_types.py::test_array_headers_are_isolated[True] PASSED        [ 75%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[i4] PASSED [ 76%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[object] PASSED [ 78%]
tests/test_wiring.py::test_layer1_boundary_and_no_reference_imports PASSED [ 79%]
tests/test_wiring.py::test_standard_mode_and_immutability PASSED         [ 80%]
tests/test_wiring.py::test_unknown_mode_raises PASSED                    [ 82%]
tests/test_wiring.py::test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops PASSED [ 83%]
tests/test_wiring.py::test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots PASSED [ 84%]
tests/test_wiring.py::test_rung3_degree_strength_swap_preserves_unequal_weight_margins PASSED [ 85%]
tests/test_wiring.py::test_rung4_region_swap_preserves_region_pairs_and_rung3 PASSED [ 87%]
tests/test_wiring.py::test_rung5_spatial_swap_requires_coords_and_enforces_radius PASSED [ 88%]
tests/test_wiring.py::test_exchangeable_draws_determinism_and_non_degeneracy PASSED [ 89%]
tests/test_wiring.py::test_apply_lesion_modes_and_whole_wiring_first_order PASSED [ 91%]
tests/test_wiring.py::test_make_matched_random_mask_stratification_and_fallback PASSED [ 92%]
tests/test_wiring.py::test_logging_and_diagnostics_keys PASSED           [ 93%]
tests/test_wiring.py::test_rung5_spatial_swap_partial_and_all_nonfinite_coords PASSED [ 94%]
tests/test_wiring.py::test_matched_random_mask_nearest_bin_strict_and_info PASSED [ 96%]
tests/test_wiring.py::test_matched_random_mask_high_degree_tail_bin_preservation PASSED [ 97%]
tests/test_wiring.py::test_explicit_zero_degree_handling_and_chunked_swaps PASSED [ 98%]
tests/test_wiring.py::test_empty_wiring_diagnostics_zero_turnover PASSED [100%]

============================== 78 passed in 4.53s ==============================
```

---

## Wave 3 Review Hardening

**Date:** 2026-12-11
**Branch:** `feat/wave3-runner-spectral` (`master` untouched at `43ba741`)
**Commit range:** `ba06f51`..`f42f663` (2 hardening commits on `feat/wave3-runner-spectral`, base `d35c470`)
**Updated Wave 3 file sizes:** `src/connectome/runner.py` (`370 LOC`), `tests/test_runner.py` (`464 LOC`), `src/connectome/spectral.py` (`255 LOC`), `tests/test_spectral.py` (`310 LOC`)

### Chronological Commit Log (on `feat/wave3-runner-spectral`)
1. **`ba06f51`** — `fix(runner): verify full job digest, lazy shard draws, worker specs, and safe labels` (cherry-picked from `2baa35a`)
   - **Fix 1 (Path-safe labels in `SweepConfig`)**: Added `_validate_label` inside `_coerce_tuple` (`src/connectome/runner.py`) rejecting empty/whitespace-only labels, `.` / `..`, absolute paths, and `/`, `\`, or `\x00` in `rungs`, `experiments`, and `lesions` with `ValueError`.
   - **Fix 2 (Full `job_input_digest` resume verification)**: Added `_connectome_meta_digest` and `_job_input_digest` over `base_fingerprint`, `regions`/`cell_types`/`sides`/`coords`, `sim_cfg` (`DEFAULT_SIM_CFG`), `ExperimentSpec`, `lesion_mode` + `lesion_mask` bytes (`b"intact"`), `rung`, `draw_id`, `job.seed`, `base_seed`, and sorted `rewire_kwargs`. Stored `job_input_digest` in `.npz` outputs and `_build_record`; `_load_cached_job` preserves `"Stale cache fingerprint mismatch"` for `base_fingerprint` and raises `ValueError("Stale cache job input mismatch ...")` if `job_input_digest` or `job_spec` differs.
   - **Fix 3 (Lazy per-draw shard execution)**: Replaced `make_exchangeable_draws` in `run_sweep` with seed-equivalent per-rung `hub` materialization (`r_rng = np.random.default_rng(r_seed)`, `hub_seed`, `draw_seeds`) and iteration solely over pending `draw_id`s, dropping each `wired_conn` after its batch and `hub` after the rung.
   - **Fix 4 (`ExperimentSpec` forwarded to `ProcessPoolExecutor` workers)**: Resolved `spec = EXPERIMENTS[job.experiment]` in `run_sweep` and forwarded `spec` in the task tuple to `_execute_job`, calling `register_experiment(spec)` when `EXPERIMENTS.get(spec.name) != spec`.
   - Added 4 tests in `tests/test_runner.py` (`test_sweep_config_rejects_unsafe_path_labels`, `test_resume_invalidates_on_any_result_changing_input`, `test_lazy_shard_draws_only_materialize_pending_and_match_exchangeable_draws`, `test_custom_and_modified_experiment_spec_in_process_pool`; 9 tests total).
2. **`f42f663`** — `fix(spectral): normalize wide MP variance and bound dense ARPACK fallbacks` (cherry-picked from `a92158c`)
   - **Fix 5 (Wide-matrix MP variance normalization)**: Updated `activation_spectrum` (`src/connectome/spectral.py`) to use `mp_sigma2 = float(total_var / n_feat)` and centered degrees of freedom `t_eff = max(1, t_len - 1)` in `mp_edge = float(mp_sigma2 * (1.0 + np.sqrt(n_feat / t_eff)) ** 2)`.
   - **Fix 6 (`MAX_DENSE_N` guard on ARPACK dense fallback)**: Added `MAX_DENSE_N = 2048` blocking `.toarray()` / `todense()` fallbacks when `n > MAX_DENSE_N` across `graph_spectrum`, `_arpack_top`, `_algebraic_connectivity`, and the ER baseline path; on ARPACK nonconvergence above `MAX_DENSE_N`, logs a warning and returns `"converged": False` with `np.nan` for non-converged entries.
   - Added 2 tests in `tests/test_spectral.py` (`test_graph_spectrum_no_dense_fallback_above_max_dense_n`, `test_activation_spectrum_wide_matrix_mp_normalization`; 9 tests total).

### Verification (`python3 -m pytest -v`)
Command run on `feat/wave3-runner-spectral` (`f42f663`):
```text
$ python3 -m pytest -v
============================= test session starts ==============================
platform darwin -- Python 3.12.7, pytest-8.3.5, pluggy-1.6.0 -- /Users/anirudhraghav/.pyenv/versions/3.12.7/bin/python3
cachedir: .pytest_cache
rootdir: /Users/anirudhraghav/Desktop/Personal-projects/connectome
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.12.1, hydra-core-1.3.8, langsmith-0.14.12
collecting ... 
collecting 14 items                                                            
collected 84 items                                                             

tests/test_data.py::test_load_connectome_formats_and_filtering[.csv] PASSED [  1%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.parquet] PASSED [  2%]
tests/test_data.py::test_load_connectome_formats_and_filtering[.feather] PASSED [  3%]
tests/test_data.py::test_load_connectome_col_map_and_optional_omitted PASSED [  4%]
tests/test_data.py::test_load_connectome_errors PASSED                   [  5%]
tests/test_data.py::test_load_binary_connectome PASSED                   [  7%]
tests/test_data.py::test_save_and_load_npz_roundtrip PASSED              [  8%]
tests/test_data.py::test_select_population_and_load_mask PASSED          [  9%]
tests/test_data.py::test_make_synthetic_connectome_structure_and_determinism PASSED [ 10%]
tests/test_data.py::test_load_mask_thr_typed_matches_whole_cell_type PASSED [ 11%]
tests/test_data.py::test_save_and_load_npz_preserves_metadata_types PASSED [ 13%]
tests/test_data.py::test_npz_meta_format_versioning PASSED               [ 14%]
tests/test_data.py::test_npz_intermediate_44ae27d_unversioned_typed_meta PASSED [ 15%]
tests/test_data.py::test_npz_meta_format_override_and_ambiguous_tags PASSED [ 16%]
tests/test_experiments.py::test_layer2b_boundary_and_no_reference_imports PASSED [ 17%]
tests/test_experiments.py::test_registry_register_and_unknown_errors PASSED [ 19%]
tests/test_experiments.py::test_determinism_paired_structure_and_rhythm_drive PASSED [ 20%]
tests/test_experiments.py::test_all_three_experiments_evoke_targets_readouts_and_pass_gates PASSED [ 21%]
tests/test_experiments.py::test_calibration_gate_failure_modes PASSED    [ 22%]
tests/test_experiments.py::test_disconnected_circuit_fails_calibration_gate_with_and_without_conn PASSED [ 23%]
tests/test_experiments.py::test_run_experiment_rush_hour_guard_and_enforcement PASSED [ 25%]
tests/test_experiments.py::test_shuffled_global_elevation_requires_intact_baseline PASSED [ 26%]
tests/test_experiments.py::test_zero_input_warning_require_inputs_and_logging PASSED [ 27%]
tests/test_runner.py::test_layer3a_boundary_and_no_reference_imports PASSED [ 28%]
tests/test_runner.py::test_sweep_config_validation_and_immutability PASSED [ 29%]
tests/test_runner.py::test_iter_jobs_sharding_coverage_and_cross_process_determinism PASSED [ 30%]
tests/test_runner.py::test_run_sweep_end_to_end_wiring_lesion_resume_and_parallel PASSED [ 32%]
tests/test_runner.py::test_run_sweep_rung5_radius_guard_sharding_and_warning_log PASSED [ 33%]
tests/test_runner.py::test_sweep_config_rejects_unsafe_path_labels PASSED [ 34%]
tests/test_runner.py::test_resume_invalidates_on_any_result_changing_input PASSED [ 35%]
tests/test_runner.py::test_lazy_shard_draws_only_materialize_pending_and_match_exchangeable_draws PASSED [ 36%]
tests/test_runner.py::test_custom_and_modified_experiment_spec_in_process_pool PASSED [ 38%]
tests/test_sim.py::test_layer2a_boundary_and_no_reference_imports PASSED [ 39%]
tests/test_sim.py::test_determinism_seed_variation_and_immutability PASSED [ 40%]
tests/test_sim.py::test_excitatory_drive_and_rhythm_drive_increase_rates PASSED [ 41%]
tests/test_sim.py::test_inh_gain_suppresses_postsynaptic_target PASSED   [ 42%]
tests/test_sim.py::test_refractory_cap_and_adaptation PASSED             [ 44%]
tests/test_sim.py::test_counts_window_alignment_and_dtypes PASSED        [ 45%]
tests/test_sim.py::test_empty_connectome_and_validation_errors PASSED    [ 46%]
tests/test_sim.py::test_time_grid_onset_step_validation PASSED           [ 47%]
tests/test_sim.py::test_onset_boundary_consistency_with_float_dt PASSED  [ 48%]
tests/test_sim.py::test_rush_hour_check_global_and_per_region PASSED     [ 50%]
tests/test_sim.py::test_logging_outputs PASSED                           [ 51%]
tests/test_spectral.py::test_layer3b_boundary_and_no_reference_imports PASSED [ 52%]
tests/test_spectral.py::test_erdos_renyi_baseline_determinism_density_and_immutability PASSED [ 53%]
tests/test_spectral.py::test_graph_spectrum_edge_cases_disconnected_and_large_sparse PASSED [ 54%]
tests/test_spectral.py::test_graph_spectrum_arpack_fallback PASSED       [ 55%]
tests/test_spectral.py::test_graph_spectrum_no_dense_fallback_above_max_dense_n PASSED [ 57%]
tests/test_spectral.py::test_graph_spectrum_girko_wigner_scaling PASSED  [ 58%]
tests/test_spectral.py::test_activation_spectrum_pr_mp_edge_sim_types_and_held_out PASSED [ 59%]
tests/test_spectral.py::test_activation_spectrum_wide_matrix_mp_normalization PASSED [ 60%]
tests/test_spectral.py::test_logging_outputs PASSED                      [ 61%]
tests/test_types.py::test_connectome_defaults_and_immutability PASSED    [ 63%]
tests/test_types.py::test_connectome_meta_default_is_independent PASSED  [ 64%]
tests/test_types.py::test_sim_result_defaults_and_immutability PASSED    [ 65%]
tests/test_types.py::test_paired_sim_result_instantiation_and_immutability PASSED [ 66%]
tests/test_types.py::test_constructor_alias_mutations_do_not_leak PASSED [ 67%]
tests/test_types.py::test_direct_payload_writes_and_setflags_raise PASSED [ 69%]
tests/test_types.py::test_frozen_csr_blocks_structural_edits_and_allows_reads PASSED [ 70%]
tests/test_types.py::test_noncanonical_csr_is_canonicalized_before_freezing PASSED [ 71%]
tests/test_types.py::test_frozen_csr_eliminates_explicit_zeros_and_cancelling_duplicates PASSED [ 72%]
tests/test_types.py::test_object_dtype_and_metadata_freezing PASSED      [ 73%]
tests/test_types.py::test_pickle_roundtrip_preserves_frozen_csr_and_readonly_arrays PASSED [ 75%]
tests/test_types.py::test_array_headers_are_isolated[False] PASSED       [ 76%]
tests/test_types.py::test_array_headers_are_isolated[True] PASSED        [ 77%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[i4] PASSED [ 78%]
tests/test_types.py::test_metadata_rejects_numpy_record_views[object] PASSED [ 79%]
tests/test_wiring.py::test_layer1_boundary_and_no_reference_imports PASSED [ 80%]
tests/test_wiring.py::test_standard_mode_and_immutability PASSED         [ 82%]
tests/test_wiring.py::test_unknown_mode_raises PASSED                    [ 83%]
tests/test_wiring.py::test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops PASSED [ 84%]
tests/test_wiring.py::test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots PASSED [ 85%]
tests/test_wiring.py::test_rung3_degree_strength_swap_preserves_unequal_weight_margins PASSED [ 86%]
tests/test_wiring.py::test_rung4_region_swap_preserves_region_pairs_and_rung3 PASSED [ 88%]
tests/test_wiring.py::test_rung5_spatial_swap_requires_coords_and_enforces_radius PASSED [ 89%]
tests/test_wiring.py::test_exchangeable_draws_determinism_and_non_degeneracy PASSED [ 90%]
tests/test_wiring.py::test_apply_lesion_modes_and_whole_wiring_first_order PASSED [ 91%]
tests/test_wiring.py::test_make_matched_random_mask_stratification_and_fallback PASSED [ 92%]
tests/test_wiring.py::test_logging_and_diagnostics_keys PASSED           [ 94%]
tests/test_wiring.py::test_rung5_spatial_swap_partial_and_all_nonfinite_coords PASSED [ 95%]
tests/test_wiring.py::test_matched_random_mask_nearest_bin_strict_and_info PASSED [ 96%]
tests/test_wiring.py::test_matched_random_mask_high_degree_tail_bin_preservation PASSED [ 97%]
tests/test_wiring.py::test_explicit_zero_degree_handling_and_chunked_swaps PASSED [ 98%]
tests/test_wiring.py::test_empty_wiring_diagnostics_zero_turnover PASSED [100%]

============================== 84 passed in 5.73s ==============================
```
## Wave 4 — Trial variation, γ KC appendix and sweep reductions

Branch `feat/wave4-analysis` starts at Wave 3 revision `37345d4`. Baseline `python3 -m pytest -q` reported `84 passed in 5.94s`.

- `48f066a` adds descriptive statistics with seeded percentile bootstrap in bounded batches. Empirical variance components weight every observed trial equally. Between-draw variation includes finite-seed noise. Use a single rung, lesion and population per decomposition.
- `245967e` compares onset-relative population trajectories over shared timestamps. The causal filter uses seconds for time constants. Fluorescence comparisons keep units separate and omit rate MAE. No local aragon.csv was available. The built-in fixture is synthetic. CSV inputs use time_s or time_ms, rate_hz or dff, optional cell_id.
- `2b2f184` reads one runner archive at a time, verifies base and within-draw wiring fingerprints and retains failed guards in trials. Passing pairs use the same experiment, wiring, lesion mode and seed index. Actual RNG seeds vary by lesion. Interactions subtract both single deficits from the combined deficit. Summaries weight shuffled draw means equally and use individual seeds for standard wiring.

### Verification

- `python3 -m pytest -v tests/test_aggregate.py` — 10 passed in 0.43s.
- `python3 -m pytest -q tests/test_appendix.py` — 5 passed in 1.14s.
- `python3 -m pytest -q tests/test_results.py` — 3 passed in 0.83s.
- `python3 -m pytest -v` — 102 passed in 6.72s.
- Layer imports and git status checked. New module lengths were 85, 116 and 120 lines respectively. No reference edits.
- Temporary-directory smoke through run_sweep and summarize_results used make_synthetic_connectome(150), vinegar, seed 0, one standard job and 100 Rung 1 draws, one seed each. SimConfig overrides were duration_ms=150, onset_ms=50, bg_rate_hz=25, bg_amp=4.5, noise_std=1, w_scale=0.15, inh_gain=1.1. All 101 jobs passed the guard. Mean evoked γ KC / whole-brain Hz were 0.236000 / 1.340667 for Rung 1 and 0.800000 / 2.066667 for standard. This exercised the reduction only.

## Layer 3 and Layer 4 integration review

On `feat/wave4-analysis` following `4d3dd89`, all seven findings received regression coverage.

- `8a9a592` hashes the full sweep design separately from the per-job identity and saves the neuron metadata digest. Shard index, worker count and output location are execution details. Default runs include standard and Rungs 1–4. Explicit Rung 5 still requires a prespecified radius.
- `e072545` rejects k above N−2 for sparse graphs exceeding the dense limit. Tests cover N−1, N and N+1.
- `981456a` filters failed or missing validity flags before partitioning variance and requires a single lesion direction. An all-failed selection raises.
- `093513d` filters deviations around each cell’s prestimulus mean for fluorescence scoring. Constant 5 and 7 Hz cells produce zero evoked delta.
- `7fe167c` validates sweep and neuron metadata digests in reductions. Two shards with identical designs combine successfully. A smaller overwrite leaving an obsolete seed, shifted cell types and legacy jobs missing provenance each raise. Regenerate older sweeps in a fresh directory.

`python3 -m pytest -v` reported `110 passed in 6.33s` (eight added cases). `git diff --check` produced no output. Local mainline is `master`. Layer 3 tip `37345d4` is an ancestor of Layer 4, allowing sequential fast-forward merges.

## Wave 5 and end-to-end pipeline — feat/wave5-hypotheses

Started from merged `master` at `ca32c3c`. [Methods, results, reproduction and interpretation](docs/hypotheses.md).

- `b683d94` aligns independent trial-averaged population traces, with a signed unit-free odor-step correlation. The 39-row CC BY 4.0 excerpt was checked against all four two-photon γ compartment sheets of the original workbook. See [data provenance](data/README.md).
- `6ff26b4` verifies a complete intact experiment × seed grid and reduces scores per graph. `a696031` adds inclusive ranks, conservative guard handling, Holm decisions, known-null controls, three bounded raster controls and a label-permutation Wasserstein test with KS and U diagnostics.
- `41fe00d` implements nonnegative block gains with pruning, guard penalties and held-out noise evaluation. `c8b3cc4` adds joint Holm sensitivity. `aa92682` connects runner, reduction, variance, calibration, spectra, recorded-data comparison and optional optimization. `074cdbd` records both hypotheses, decision criteria, figure and sensitivity results.
- `python3 -m pytest -v` passed 121 tests in 8.54s at the first module gate. Standalone pytest initially failed to import the scripts directory in the CLI test. Switched to subprocess coverage from an external working directory. `pytest -q tests/test_pipeline.py` reported 4 passed in 3.90s. Final `python3 -m pytest -v` reported 126 passed in 10.75s. `git diff --check ca32c3c HEAD` was clean. New imports respect the layer boundary. Reviewed module lengths of 204 lines for hypothesis (including the three raster controls), 120 for RL, 152 for appendix and 157 for results.
- `python3 scripts/run_pipeline.py --synthetic --n-draws 4 --n-seeds 2` verified 126 paired jobs and withheld wiring decisions. `python3 scripts/run_pipeline.py --synthetic --n-draws 100 --n-seeds 2 --n-jobs 3 --out-dir outputs/layer5/sweep --optimize` verified 3,006 paired jobs from run_sweep. No activity failures. All 100 wirings per rung were distinct. Known-null raw rejection counts were 5, 4, 3, 4, 8 per 100 independent networks. Native composite 2.228114 Hz. Five-rung Holm p-values 0.049505, 0.049505, 0.712871, 1, 1. The 12 independent five-trial model batches vs three flies gave W₁ 0.575375 and exact p 22/455. With all six tests in one family, smallest adjusted p 0.059406. The optimizer retained 63.2% of edges and lost the vinegar response despite higher held-out reward.
- `python3 scripts/run_pipeline.py --data-dir reference/connectome-exploration/site/public/data --native-only --n-seeds 1 --out-dir outputs/layer5/native-check` verified three paired jobs on 165,122 neurons with 6,206,071 edges. All activity guards passed. Looming 0 Hz, vinegar 0.105603 Hz and female fly 0 Hz failed the 1 Hz criterion. Biological wiring inference and specific lesion analysis remain pending adequate intact responses.

## NYU Torch CPU feasibility pilot — 2026-12-12

Commit `f117de0` on feat/wave5-hypotheses adds [submission, monitoring, retry and transfer instructions](docs/torch-pilot.md) based on NYU Research Technology Services guidance. The user already has an allocation. Torch requires the exact Account column from my_slurm_accounts. No partition or GPU was requested. Noninteractive SSH authentication failed before any job was submitted. The user confirmed cluster access is user-managed. No Torch IDs, cluster timings or charges were observed. No data were sent to a remote service.

### Input and local method

- Verified the binary loader and NPZ round trip on 165,122 neurons, 6,206,071 edges, cutoff 5. Wiring SHA-256 `3b2110f0a6a52eb7f565211d79f62b8247a96b811596aa1001f18557d82877e8`, metadata digest `9e4bc8b151bcbb8dc048b26ccd37d9ed69e5edf8ba761db013940ca2898843e6`. Input/readout populations were 185/2 for looming, 157/1,654 for vinegar and 275/4 for female fly. The package uses the four original input files.
- Emulated six Slurm indices locally, two concurrent workers, one CPU thread each. Used Python 3.12.7, NumPy 1.26.4, SciPy 1.17.1 and pandas 2.2.3. Reproduction from the repository root follows. Sequential execution yields the same job identities.

```bash
export SLURM_SUBMIT_DIR="$PWD" SLURM_ARRAY_TASK_COUNT=6
export PILOT_DATA=reference/connectome-exploration/site/public/data PILOT_OUTPUT=outputs/torch-local
export PILOT_PYTHON="$(command -v python3)"
for i in 0 1 2 3 4 5; do
  SLURM_JOB_ID="local-$i" SLURM_ARRAY_TASK_ID="$i" bash scripts/torch_pilot.sbatch run || break
done
SLURM_JOB_ID=local-summary bash scripts/torch_pilot.sbatch summarize
```

| Task | Condition | Derived seed | Readout ΔHz | Local elapsed seconds |
|---|---|---:|---:|---:|
| 0 | looming | 1244274757 | 0 | 33.081 |
| 1 | looming | 1704242927 | 0 | 33.067 |
| 2 | vinegar | 2087689599 | 0.105603 | 33.171 |
| 3 | vinegar | 1197079879 | 0.048368 | 33.178 |
| 4 | female fly | 602441134 | 0 | 255.860 |
| 5 | female fly | 448448193 | 0 | 255.820 |

Final two jobs used about 35 seconds of user CPU each despite longer wall time. Local reduction took 1.302 seconds. All six guards passed. Mean readouts were 0, 0.07698509111514 and 0 Hz respectively. All three missed the 1 Hz intact threshold. Use this as the local comparison for Torch. Hold larger sweeps and specific lesion interpretation until intact calibration improves.

### Checks

- `bash -n` passed separately on setup_torch.sh, submit_torch.sh and torch_pilot.sbatch. `python3 -m pytest -v` reported 126 passed in 11.06s.
- `python3 scripts/package_torch.py` produced 35,751,892 bytes under outputs, SHA-256 `3d4221d77c39075b6d1bba3b6eef7f25e04527802cac97f94d805e5581f1848c`. Verified checksum and unpacked 22 members into a temporary directory. A local sbatch stub confirmed account forwarding, 0–5 array with concurrency two, and afterok dependency. Missing-archive reduction exited 1. After copying just the six archives, the extracted reducer reproduced report.json byte for byte. Linux package bootstrap, actual scheduling, account authorization, and node performance still require a user-run Torch pilot.

## 2026-12-12 — Mainline integration and 100 paired runs per task

- Fast-forwarded local master from ca32c3c to d1efdc6 with `git merge --ff-only feat/wave5-hypotheses`. No main branch or Git remote was configured. Commit 594cee6 added fixed-task aggregation. Commit a3d4c8f integrated CLI reporting, Torch packaging, documentation and scheduler tests.
- Default Torch submission uses 300 intact standard jobs with six concurrent slots, followed by afterok reduction. Two-seed rehearsal remains selectable. Separate output directories avoid crossing sweep digests. Use docs/torch-pilot.md for commands, papers and interpretation. No real cluster access or submission.
- Average paired stimulus-minus-blank Hz over seeds within each matched ROI, then equally across the three tasks. Bootstrap independent seed samples within tasks 2,000 times. Missing or duplicate pairs reject reduction. Failed guards withhold affected means and composite. The 1 Hz threshold stays per task. Neither animal variability nor rewiring uncertainty is estimated here.
- Ran `python3 scripts/run_pipeline.py --synthetic --native-only --n-seeds 100 --n-jobs 3 --out-dir outputs/torch-100-check` and repeated with verified resume. Verified 300 jobs, zero failed guards. Looming 2.818333, vinegar 1.892525, female fly 3.148333 Hz. Equal-task mean 2.619731 Hz with percentile 95% interval [2.552771, 2.689080]. Response gate true for this synthetic fixture only.
- `python3 -m pytest -v` reported 129 passed in 11.44s including local stub tests for both array sizes, dependency, last shard and missing archive refusal. `git diff --check` and `bash -n` on each shell and sbatch script passed.
- `python3 scripts/package_torch.py` produced outputs/connectome-torch-100.tar.gz (35,755,112 bytes, SHA-256 02464a30f3f2c8c271da31b0830f8832e90d3a14abc5857fb619986546610223). Verified digest, extracted to a temporary directory, copied outputs/torch-local/standard to outputs/torch-native-2/standard and ran `bash scripts/torch_pilot.sbatch summarize 2` with local Python and simulated Slurm environment. Verified 6 jobs. All three MaleCNS readouts matched previous report exactly, mean 0.025662 Hz, no failed guards, response gate false. Hold lesion interpretation pending intact calibration. The 100-seed MaleCNS result remains unmeasured.

## 2026-12-12 — FlyScope presentation on parent e6f5b6a

- Added a standalone browser presentation outside the simulation package at the user's request. Figure 6 walking rig illustration and synchronized schematic airflow accompany separate Figure 5 two-photon recordings. The model is the saved synthetic appendix trace. No new biological trials or cluster runs. Sources, interpretation and live demo steps in docs/flyscope.md.
- `python3 scripts/package_presentation.py` created outputs/FlyScope.html with embedded assets. Compared all three individual traces and timestamps against the 39 CSV rows, their mean with the displayed trace and the model series with the Layer 5 report. Checked embedded resources. All passed.
- Started `python3 -m http.server 8765 --bind 127.0.0.1 --directory presentation`. HTTP verification passed for index and four assets. Exercised JavaScript with simulated DOM elements at onset (0.026 ΔF/F₀ and 12.84 filtered Hz) and Fly 2's last sample (0.069 and 13.80). Browser host unavailable and headless Brave could not initialize its display, so visual layout and fullscreen remain unverified.
- `python3 -m pytest -v` reported 129 passed in 12.57s. The Python regression suite covers the underlying framework, independently of the presentation checks.

## 2026-12-12 — FlyScope paired controls on feat/flyscope-conditions

- First pushed all four existing branches to origin and verified remote tips with git ls-remote. Wave 3 37345d4, Wave 4 ca32c3c, Wave 5 d1efdc6 and master b75e289. Created the visualization branch from master. GitHub reports feat/wave3-runner-spectral as its default branch, so the intended PR base is explicitly master.
- Ran `python3 scripts/export_conditions.py` on the 150-cell synthetic graph. Each of 500 paired simulations passed the guard. Reused the same task-specific seeds for matched blanks, verifying equality across courtship variants. Before-onset activity agrees in all arms. Mean changes in Hz from the exported 50 ms bins reproduce the 100-seed run (looming 2.818333, vinegar 1.892525, both courtship cues 3.148333). Isolated visual drive gave 2.451667 Hz and isolated arousal 0.705 Hz.
- Preserved the imaging view and added three simulation views with a shared blank comparison. Generated a new male fly and display illustration. The disk and female silhouette depict experimental inputs. No recorded movement or new MaleCNS results. See docs/flyscope.md for demo and regeneration.
- `python3 scripts/package_presentation.py` produced the self-contained outputs/FlyScope.html. Headless Chromium via temporary Playwright script `/private/tmp/flyscope-browser/bin/python /private/tmp/check_flyscope.py` tested the local server and file URL. Both passed view switching, playback, blank removal of visual cues, separate courtship arms, methods, recorded values, and horizontal layout checks at 390, 1024 and 1366 px. Inspected looming and courtship screenshots. Addressed a rounding error at +0.705 Hz. `python3 -m pytest -v` reported 131 passed in 16.38s. `git diff --check` passed.

## 2026-12-12 — Repository README and experimental literature on parent 5709098

- Documented all three registered tasks and their controls. Linked Klapoetke and Ache for looming, Semmelhack & Wang and Aragon for vinegar, and Ribeiro and Hindmarsh Sten for courtship. Separated the Figure 5 measurement source from the Figure 6 illustration. Distinguished the synthetic LC10a and pC1 inputs from physiological P1 gain modulation. Added anatomical and bootstrap references.
- Verified all 23 local file/directory links against tracked paths. `python3 scripts/run_pipeline.py --synthetic --native-only --n-seeds 2 --out-dir outputs/readme-check` verified 6 jobs and passed the response gate. `python3 scripts/run_pipeline.py --synthetic --n-draws 4 --n-seeds 2 --out-dir outputs/wiring-smoke` verified 126 jobs, withheld all five wiring decisions as expected and returned KC permutation p = 0.04835164835164835. `python3 -m pytest -v` reported 131 passed in 11.74s.

## 2026-12-12 — Proposal alignment: calibration, lesions, NMF, Torch multi-CPU on feat/lesion-nmf-dissociation

- Reviewed the repository against the NeurIPS proposal draft and found five gaps: MaleCNS response floor, no lesion run, embodiment and rhythm, thin dimensionality analysis, and 3 tasks against 10–20 proposed. Plan and status are in IMPLEMENTATION_PLAN.md (Phase 2).
- **Floor diagnosis.** MaleCNS selectors match real cells (LPLC2 185, DNp01 2, γ KC + MBON 1,654, LC10a 275). Under the default looming ramp, LPLC2 fired at 3.6 Hz and DNp01 at 0 Hz. One paired MaleCNS simulation took about 29 s per condition. `scripts/calibrate_drive.py --gains 1 1.5 2 3 4 6 8 --n-jobs 9` chose gains from a 40 Hz driven-input target (outputs/malecns/drive_calibration.json): looming 4 (input 56 Hz, readout 26.0 Hz), vinegar 6 (77 Hz, 2.44 Hz), female fly 6 (60 Hz, 0.00 Hz), lc4_escape 4 (97.8 Hz), co2_avoidance 3 (10.7 Hz), reward_dan 1.5 (1.07 Hz), punishment_dan 1 (inputs already 230 Hz, 0.77 Hz), courtship_song 8 (target not reached, 27 Hz input), backward_walk 8 (0.89 Hz). Every grid point passed the activity guards.
- **Calibrated native gate.** `run_pipeline.py --native-only --n-seeds 2 --drive-calibration ...` gave looming 15.67 Hz, vinegar 2.35 Hz and female fly 0.17 Hz, with guards passing. The gate failed on courtship only: DNa02 and pIP10 stay silent across all LC10a gains.
- **New modules.** `dissociation.py` (Layer 4D) and `latent.py` (Layer 4E, NMF). The runner gained `common_lesion_seeds`, `rhythm` and block sharding, plus pooled intact baselines. Six extended tasks were added with categories. Torch got `torch_sweep.sbatch` and `submit_sweep.sh` (16 CPUs per shard, dependent reducer, `all` chains calibration).
- **Code review (/code-review high) found three issues, all fixed.** (1) docs/dissociation.md was untracked although packaged: now committed. (2) Cosine task separability ignored magnitude, so silent surrogates could score 1.0: graphs with any task centroid below 10% of the pooled median norm are now invalid and count as exceedances. (3) Lesion A shared the vinegar readout's cells: lesion A is now γ KC only, readouts exclude all lesion and control cells (vinegar scored on MBONs), controls cannot draw from readouts, and empty readouts raise.
- **Crossover flaw found in the first MaleCNS 2×2** (8 seeds, pre-fix design, 20 min on 8 CPUs). Lesion A raised the looming response by 8.1 Hz and changed vinegar by −0.15 Hz. DDI was 24.3 Hz although lesion A impaired nothing. Crossover now requires d′(A, reward) > 0 and d′(B, threat) > 0. Lesion B removed 14.5 Hz of the 15.7 Hz looming response and none of vinegar (positive control). 3 of 80 jobs failed guards. NMF (342 driven cells excluded) kept 3 components (91.9%): visual PVLP/AVLP, olfactory PN/LH and VNC. Task separability was 0.99.
- **Synthetic smoke after the fixes.** `run_dissociation.py --synthetic --n-draws 4 --n-seeds 2 --n-jobs 8 --extra-tasks female_fly` verified 630 jobs. Native DDI was 0.00 Hz with no crossover, because removing γ KC outputs raised the toy MBON response. NMF k = 4 (91.1%), separability 0.35. The earlier 2.54 Hz "crossover" came from the lesion/readout overlap. `run_pipeline.py --synthetic --n-draws 4 --n-seeds 2 --nmf` reproduced the published native readouts (2.833, 2.417, 1.434 Hz; T = 2.228).
- `python3 -m pytest -q` reported 155 passed. `bash -n` passed on both new shell scripts, and the stubbed-sbatch tests cover array, dependency, `all` chaining and shard argument routing.
- **Corrected MaleCNS 2×2** (`run_dissociation.py --data-dir ... --rungs --n-seeds 8 --n-jobs 8 --drive-calibration ...`, 19 min 43 s wall, 8,796 s user). The readouts were 97 MBONs and 2 DNp01, and lesions were A = 1,557 γ KC and B = 311 LPLC2/LC4. Intact responses: vinegar 6.71 ± 0.34 Hz, looming 14.50 ± 2.04 Hz. Deficits: A on vinegar −3.54 Hz (MBON response increased), A on looming −0.25 Hz, B on looming 14.50 Hz, B on vinegar 0.10 Hz. DDI 12.63 Hz, from lesion B alone. Crossover false. Sign-flip p = 0.015625 over 6 valid seeds. Guard failures: looming/B_ctrl seed 1, vinegar/A seed 4, vinegar/A_ctrl seed 1. NMF k = 2 (90.6%): PVLP/AVLP visual and VA2/DM1 PN plus lateral horn olfactory components. Separability 0.993, PR 1.00. The latent lesion shift was 8.99 for B on looming and 0.08 for A on vinegar. Conclusion: a single dissociation (threat pathway) and no double dissociation with the γ KC lesion.

## 2026-12-12 — Two-day Torch plan and sweep speedups

- Request: make the Torch run finish within two days with fewer runs. The earlier plan was about 280–400 CPU-hours across calibration, the wiring sweep (3 tasks × 2 seeds), the lesion sweep (2 seeds) and a reducer with a serial 2-hour appendix.
- **Bottleneck found.** Rung 3–5 rewiring ran 10 × |E| = 62,060,380 swap attempts in Python, with two scalar RNG calls and a NumPy distance per attempt. That cost 4.9 µs per attempt for rung 3 and 7.2 µs for rung 5 (5–8 minutes per rewire), in the main process while every worker sat idle. Chunked vectorized draws and plain-float radius checks cut this to 1.45 and 2.4 µs. A full rewire now takes 83.5 s (rung 3, 61,699,482 accepted) or 160.2 s (rung 5 at radius 60,000, 43,478,404 accepted). Rungs 1–2 take about 2 s. The peak RSS of a rewiring process is 3.2 GB, and a pickled graph is 89 MB.
- **Runner.** Hubs are computed alongside intact baselines. Workers rewire upcoming draws (lookahead ⌈workers/batch⌉ + 2) while earlier draws simulate, and queued simulations are throttled to the worker count. Pooled results equal serial results (new test). The swap sampler version enters the sweep digest when a swap rung is present.
- **Design.** `run_dissociation.py` now reports `intact_wiring` from its intact jobs, with the same statistic and calibration guard as `run_pipeline.py`. `run_pipeline.py --appendix-only` runs the 60 appendix trials over `--n-jobs`; the synthetic parallel result is identical to the serial one (KC permutation p = 0.04835164835164835, 10 s on 6 CPUs). `submit_sweep.sh` gained `rehearse`, `fast` (99 draws per rung, 1 seed, 20 shards × 20 CPUs, 2 h limit, 8-CPU reducer, 20-CPU appendix job) and `appendix`. The worker reuses `config/malecns_drive_calibration.json`. Fast grid: 496 graphs × 2 tasks × 5 lesion conditions = 4,960 pairs, about 135 CPU-hours.
- **Real-scale check** (`run_dissociation.py --data-dir ... --rungs rung3_degree_strength_swap --n-draws 4 --n-seeds 1 --n-jobs 6 --drive-calibration config/malecns_drive_calibration.json`): 50 jobs, 3,980 s of user CPU, about 73 s per pair including rewiring. Wall time was 5,260 s only because the laptop entered clamshell sleep at 03:18 after the standard jobs finished (pmset log). While awake, the rung 3 phase kept all six workers busy. Three rewires in parallel workers took 87 s versus 77 s for one.
- **Guard finding (open decision 6).** All 40 rung 3 jobs failed `rush_hour_check`, only on `region_blowup` in `vnc_efferent` (94 cells; stimulus 3.69×, blank 3.65× native) and `efferent_descending` (4 cells; 3.33×, 3.44×). Global rate ratios were 0.935 and 0.927. Because invalid draws count as exceedances, rungs whose draws fail cannot reject. The guard needs a decision before the Torch run.
- `python3 -m pytest -q` reported 158 passed. `bash -n` passed on both shell scripts. The package ships the calibration file.

## 2026-12-12 — 32-CPU Torch jobs

- Request: the Torch allowance is up to 32 CPUs, so size the jobs for that.
- `submit_sweep.sh` defaults are now 32 CPUs per array task. `rehearse`/`fast` ask for 112G and 2 h; `fast` uses 12 shards (about 413 pairs each, roughly 20–30 min per shard) instead of 20 × 20 CPUs. The appendix job uses 30 CPUs and 72G, so its 60 trials run in two even rounds. The individual stages default to 32 CPUs, 64G and 25 shards. The 8-CPU reducer is unchanged. CPU counts must be positive integers.
- Memory reasoning: at most ⌈32/10⌉ + 2 = 6 rewires run at once (3.2 GB each), plus 32 simulating workers. The rehearsal's MaxRSS should confirm it.
- Wall time after start: about 30 min with all 12 shards running at once, about 5 h with `MAX_CONCURRENT=1` if 32 CPUs is the total allowance. Total stays about 135 CPU-hours.
- `python3 -m pytest -q` reported 158 passed. `bash -n` passed on both shell scripts.

## 2026-12-12 — PR #6 review fixes: intact wiring readout and stage memory

- **Intact wiring readout.** `intact_wiring` in `run_dissociation.py` scored the lesion tables, whose readouts drop every lesioned and control cell. For vinegar that left about 97 MBONs instead of the registered γ KC + MBON readout, so it was not the `run_pipeline.py` H1 test the docs described. `intact_wiring_test` now re-reads the intact archives on each task's registered readout (`EXPERIMENTS[t].readout_pattern`) and reports those cell counts as `readout_cells`. The lesion tables and DDI still use the lesion-free readouts. New test: `test_intact_wiring_scores_registered_readouts`.
- **Stage memory.** `wiring`, `dissociation` and `all` ran the same 32-worker runner as `fast` (concurrent rewires at 3.2 GB each plus 32 simulators) with only 64G. Their array and reducer default is now 112G, as for `fast`, and the `torch_sweep.sbatch` header matches. Calibration keeps 64G because it never rewires. `test_two_day_profiles` checks both.
- `python3 -m pytest -q` reported 159 passed. `bash -n` passed on both shell scripts.

## 2026-12-12 — Courtship back in the Torch plan

- Request: keep the female fly (courtship) task in the Torch run.
- `rehearse` and `fast` now pass `--extra-tasks female_fly`. Vinegar and looming remain the 2×2 lesion tasks; courtship runs every wiring and lesion condition as a third task, so the intact wiring test uses the original equal-weight three-task statistic and NMF separability covers three tasks. A later `--extra-tasks` argument overrides the default.
- Grid: 496 graphs × 3 tasks × 5 lesion conditions × 1 seed = 7,440 pairs, about 200 CPU-hours. 12 shards × 32 CPUs, about 620 pairs and 30–40 min per shard (2 h limit).
- Courtship was 0.17 Hz locally (below the 1 Hz gate). The review fix `d77756a` changed the intact wiring readout, not the courtship pathway, so check the native courtship response in the report before interpreting it.
- Synthetic smoke (`--n-draws 4 --n-seeds 1 --extra-tasks female_fly`): three tasks in `intact_wiring`, readout cells 33/8/8. `python3 -m pytest -q` reported 159 passed. `bash -n` passed.

## 2026-12-12 — PR #6 integration review and two-day Torch budget

- Reviewed the nine feature commits since the shared base, the pending event-driven simulator and full-design changes, and the additional standalone wiring package on master 338aba2. Preserved the original graph, all three tasks, 100 draws per rung, two paired seeds and five lesion conditions. No remote Torch login or Slurm submission.
- 1d0ce86 records event-based synaptic accumulation, sparse spike updates, worker lookahead and simulation provenance. Compared against the original kernel at 1813cb1 with `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python3 -u /private/tmp/check_malecns.py`. One calibrated seed per task on 165,122 neurons and 6,206,071 edges. All stimulus and blank counts and rates agreed exactly. New / prior elapsed seconds under variable local load were 26.52 / 97.67 for looming, 33.25 / 44.68 for vinegar and 10.19 / 55.89 for courtship. The 69.96 vs 198.24 s total is a local spot check, not a Torch prediction.
- 160e5fb computes the two reported radii directly. 18a4a44 excludes failed graphs from the separability floor. 0bc1d60 reads both population definitions together, reuses calibration and appendix results, reports failures and withholds incomplete native seed tests. 99cf779 adds the shared Slurm deadline, the missing Gymnasium dependency and a single appendix run in reduction. A 32-CPU single-slot schedule requests 4 h for the rehearsal array, 4 h for its reducer, 24 h for the full array and 4 h for its reducer at the limits. Queue delays and failures can still exhaust the window.
- Chromium via `/private/tmp/flyscope-browser/bin/python /private/tmp/flyscope_playback.py` passed click and Space playback from initial time for vinegar, looming and courtship on presentation/index.html and the regenerated outputs/FlyScope.html. The playback fix is d589724.
- Ran `python3 -m pytest -v` on the feature branch (162 baseline, 166 after changes in 85.30 s). An isolated integration tree used master plus the feature diff, CPython 3.12.7 with NumPy 1.26.4 and Numba 0.61.2 for master's wiring package. The unmodified local system Python lacks Numba.
- Extracted Torch package and ran `python3 scripts/run_dissociation.py --synthetic --rungs --n-seeds 2 --extra-tasks female_fly --nmf-components 2` (30 jobs, k=2, explained 0.947). Found imperfect control strata in the small synthetic fixture. Added report diagnostics and withheld native p-values and graph-level lesion decisions on mismatches. Verified the seed-0 MaleCNS masks directly: A 1,557/1,557 and B 311/311 exact, zero overlaps and zero degree or region mismatches. `python3 scripts/package_torch.py` and `cd outputs && shasum -a 256 -c connectome-torch-100.tar.gz.sha256` passed, 35,785,527 bytes, SHA-256 7e97508db18a8e804535d890c93a30131802e83b3442bda1f065dd69093ba932.
- Final integration check via `bash /private/tmp/verify-connectome-merge.sh` running `python3 -m pytest -v` reported 239 passed in 42.68 s. No changes to the shuffled guard cutoffs. Prespecify the spatial radius and check guard failures in rehearsal before using the full allocation.

## 2026-12-12 — Verification of the merged full design (after PR #6)

- Request: keep the whole experiment design, optimize, and record the session in PROGRESS.md.
- Merged simulator versus the pre-optimization kernel (`1813cb1`): identical spike counts and rates on synthetic, rung 1 and rung 3 graphs, and on MaleCNS for vinegar, looming and courtship (seed 3). MaleCNS pair 30.4–31.3 s → 9.7–10.1 s.
- MaleCNS matched controls: lesion A and B controls have 0 region and 0 degree-bin mismatches, so the new control-quality guard does not withhold lesion inference.
- MaleCNS rung 3 sweep (3 tasks, 5 lesion conditions, 4 draws, 1 seed, 4 workers): 720 s wall, 2,455 CPU-s for 78 pairs (~31 CPU-s per pair all-in), peak 2.9 GB. All rung 3 draws failed the activity guard, as before; native courtship 0.0 Hz on its 4-cell readout.
- `python3 -m pytest -q`: 166 passed, 3 skipped. PROGRESS.md records the PRs, commits, measurements and open decisions.

## 2026-12-13 — Pre-registered guard, two-task H1, calibration and 12 native seeds (`feat/guard-h1-calibration`)

- Request: fix the four blockers from the full run (R = 20,000): every H1 draw invalid, rung 3 and rung 5 calibration failures, courtship below the response gate, and only 1 of 2 valid native seeds.
- `8090cb1` pre-registered the rules in IMPLEMENTATION_PLAN.md before any re-analysed p-value: the activity guard skips superclass regions under 200 cells; H1 uses looming + vinegar (courtship stays descriptive); calibration uses the production swap budget with 500 graphs; 12 native seeds.
- Why the guard failed: native and rungs 3–5 failed only in regions of 1–94 cells; rungs 1–2 over-excite `visual_projection` (9,201 cells) and `cb_sensory` (4,868 cells), 1.37–1.50× overall.
- Calibration diagnosis, 50 fresh seeds × 100 graphs per rung (no MaleCNS data): rung 3 failed 0/50, rung 5 1/50 at budget 100 and at the production budget (10 × edges); pooled rank bins were uniform. `test_swap_kernel_detailed_balance` passes for rungs 3–5. The seed-0 failures were chance, so `wiring.py` is unchanged and nothing was re-simulated.
- `05ce9ec` `rush_hour_check_rates` with `min_region_cells`; `3945ebe` `iter_archives(min_region_cells=)` re-evaluates the guard from archived rates against native intact runs of the same task and seed, plus `--guard-min-region-cells` and `--h1-tasks`; `b940aa2` `known_null_calibration(graphs=500)` at the production budget.
- Reproduction check: recomputing with `min_region_cells=0` reproduced the archived flags for all 15,030 runs (3 / 3000 / 3000 / 2594 / 2562 / 2225 failures).
- Native run, 12 seeds (180 pairs): 0/180 guard failures, 12/12 valid seeds. DDI 11.79 Hz, sign-flip p = 0.000244, no crossover. Deficits: B looming 13.1 Hz, A vinegar −3.98, A looming −2.67, B vinegar ≈ 0. Latent DDI 5.98 (p = 0.000244), separability 0.994. A single dissociation driven by lesion B.
- Re-analysis of the 100-draw run (the previous report was kept):
  - Guard failures with the 200-cell floor: native 0/30, rung 1 3000/3000, rung 2 3000/3000, rungs 3–5 0/3000.
  - Calibration (500 graphs, 19 draws): all five rungs pass (uniformity p 0.40–0.92, false-positive rate 3.8–6.8%).
  - H1, two tasks (native 9.01 Hz; looming 15.67, vinegar 2.35 on 2 and 1,654 readout cells): rung 3 p = 0.119 (Holm 0.356), rung 4 p = 0.0198 (Holm 0.079), rung 5 p = 0.0099 (Holm 0.0495, reject). Rungs 1–2 have no valid draws.
  - Lesion DDI vs shuffles (native 20.87 Hz on 2 seeds, both valid): rung 3 p = 0.139, rung 4 p = 0.0297 (Holm 0.119), rung 5 p = 0.0099 (Holm 0.0495, reject).
  - NMF (k = 12, 81.4%): latent DDI 1.03 is not above any rung (p 0.26–0.72). Separability 0.986 exceeds rung 3 (p = 0.0099, Holm 0.0495, reject) but not rungs 4–5.
  - Appendix unchanged: simulation differs from the 3 recorded flies (permutation p = 0.0066, shape r = 0.28).
- With 100 draws the smallest p is 1/101, so a Holm rejection needs zero exceedances; the rung 5 rejections sit exactly on that floor.
- `python3 -m pytest -q`: 244 passed.

## 2026-12-13 — 1,000 draws per rung

- Request: more draws so p-values can go below the 1/101 floor. Same settings as the re-analysis (R = 20,000, 200-cell guard floor, H1 = looming + vinegar). All five rungs ran because the wiring tests require them: 150,030 pairs.
- Guard failures: native 0/30, rungs 1–2 30000/30000, rung 3 0, rung 4 3/30000, rung 5 0. Calibration is unchanged (it does not depend on the draw count): all five rungs pass.
- H1 (native 9.01 Hz), Holm: rung 3 0.225 (74/1000 shuffles ≥ native), **rung 4 0.040 (9/1000), rung 5 0.005 (0/1000)**.
- Lesion DDI (native 20.87 Hz), Holm: rung 3 0.237 (78/1000), rung 4 0.064 (15/1000), **rung 5 0.005 (0/1000)**.
- NMF (k = 12, 81.3%): separability 0.988 beats rung 3 (Holm 0.005) but not rungs 4–5 (0.136, 0.659). Latent DDI is 0.05 versus 1.03 in the 100-draw fit, because the NMF basis is refitted on each sweep; it beats no rung (p ≈ 0.72–0.75).
- Appendix unchanged (permutation p = 0.0066).

## 2026-12-13 — Pre-registered confirmatory rerun (fresh seed 20261213)

- Design as pre-registered in IMPLEMENTATION_PLAN.md (`29237ac`): run A, H1 + NMF separability, 5,000 draws per rung, 2 seeds; run B, lesion DDI, 1,000 draws per rung, 4 seeds; run C, native lesion, 32 seeds. Calibration seed 0 (all five rungs pass, uniformity p 0.40–0.92). `scripts/power_study.py` reproduces every p and Holm value in the three reports.
- Guard failures: rungs 1–2 all fail (no valid draws, p = 1), rungs 3–5 0, native 0/480.
- **H1 (run A, native 7.18 Hz):** rung 3 π̂ 14.9% [13.9, 15.9], Holm 0.448; rung 4 π̂ 1.88% [1.52, 2.30], Holm 0.076; **rung 5 0/5000 [0, 0.07%], Holm 0.001, reject and relevant** (Glass's Δ 41.5 [36.9, 46.7]). The expected rung 4 rejection did not replicate.
- **NMF separability (run A, 0.994):** **rung 3 5/5000, π̂ 0.10% [0.03, 0.23], Holm 0.006, reject and relevant**; rung 4 1.88% (Holm 0.076); rung 5 10.9% (Holm 0.329). As expected.
- **Lesion DDI (run B, native 12.0 Hz, 4 seeds):** rung 3 π̂ 16.1% (Holm 0.486); rung 4 1.1% [0.55, 1.96] (Holm 0.060); rung 5 5.8% [4.4, 7.4] (Holm 0.236). **No rung rejects; the rung 5 rejection of the 1,000-draw run did not replicate.**
- **Native lesion (run C, 32 seeds, all valid):** DDI 14.12 Hz [11.96, 16.27], sign-flip p = 0.0001 (the minimum with 10,000 flips). B looming 16.38 [14.55, 18.20], B vinegar 0.01 [−0.11, 0.14], A vinegar −3.77 [−4.03, −3.50], A looming −1.52 [−2.57, −0.47]. No crossover: lesion B removes the looming response, lesion A raises the vinegar response.
- Descriptive: latent DDI 0.08 (run B), not above any rung (π̂ 70–81%); run C latent DDI 5.12 [4.59, 5.65]. Run B's own H1 (secondary, 1,000 draws) rejects rungs 4 and 5 (rung 4 π̂ 1.1% [0.55, 1.96], not relevant).
- **Why the rung 5 DDI result moved: Besag–Clifford hub dependence.** All draws of one rung start from one hub graph drawn from the run seed, so more draws narrow the CI of π for that hub but not between hubs. At rung 5 the mean shuffled DDI was −3.07 Hz in the 1,000-draw run and +3.60 Hz here. The flip comes from lesion A's vinegar deficit: mean −2.35 → +2.60 Hz (median 0.45 → 2.22), with lesion A raising vinegar in 42% → 3% of graphs. The two π estimates (0% [0, 0.37] vs 5.8% [4.4, 7.4]) do not overlap. Re-ranking the 32-seed native DDI (14.1 Hz) gives 0/1000 against the old hub and 41/1000 against the new one. The native estimate also moved: 20.9 Hz on 2 seeds, 12.0 on 4, 14.1 on 32. H1 rung 3 (7.4% vs 14.9%) shows the same hub effect. Each run's test is valid for its own hub, but the per-hub power calculation in the pre-registration did not include between-hub variance.

## 2026-12-12 — Generalist weight-gain RL on the base connectome

- Request: RL on the base MaleCNS connectome only, with every synapse and sign kept and only the weights optimized. One model is trained jointly on looming, female fly and vinegar, checked on settings outside training, and the top 3 models are stored for the next experiment. No shuffles. Ani's `src/connectome/rl.py` is unchanged; the new code is the standalone `scripts/rl_base_weights.py` and `scripts/plot_rl_base.py`.
- Model: one log2 gain per (sending group → receiving group) block, clipped to ×0.5–×2. The groups are the pathway cell types (LPLC2, LC4, LC10a, ORN_vinegar, ORN, uPN, KCg, KC, MBON, DAN, pC1, readout DNs), and every other neuron keeps its superclass. That gives 39 groups and 407 blocks; the 242 blocks with at least 20 connections are trainable and cover 100% of synapses.
- Reward: mean over tasks of clip(ΔHz / target, −1, 1) − 0.25 × synapse-weighted mean |log2 gain|. The target is max(base ΔHz, 1 Hz). A failed activity check scores −2.25. The activity check is the whole-brain `rush_hour_check` plus a blowup/collapse check in every region of at least 200 cells, against the untuned graph on the same seed.
- Learner: antithetic NES with 16 candidates × 30 iterations, centred ranks, Adam (lr 0.05, σ 0.2), and common seeds within each iteration.
- Splits:

  | Split | What changes | Seeds |
  |---|---|---|
  | train | drive ×0.8–1.2 | 2 fresh per iteration |
  | validation | drive ×0.7 and ×1.3; picks checkpoints | 2 fixed |
  | test | the 3 trained tasks plus 6 unseen tasks (LC4 escape, CO₂ avoidance, reward DAN, punishment DAN, courtship song, backward walk) | 8 fixed |

  All seeds are disjoint and below 2**31.
- Runs: readiness and test are evaluation runs; the other four are training runs.

  | Run | Activity checks passed |
  |---|---|
  | readiness | all |
  | generalist | 540/540 |
  | looming specialist | 538/540 |
  | female fly specialist | 540/540 |
  | vinegar specialist | 540/540 |
  | test | 576/576 (8 graphs × 9 tasks × 8 seeds) |
- Readiness, base ΔHz over 4 seeds:

  | Task | Base ΔHz | At or above 1 Hz |
  |---|---|---|
  | looming | 14.0 | yes |
  | vinegar | 2.43 | yes |
  | LC4 escape | 207.7 | yes |
  | CO₂ avoidance | 10.0 | yes |
  | courtship song | 11.2 | yes |
  | backward walk | 1.39 | yes |
  | female fly | 0.08 | no (the only trained task with room to improve) |
  | reward DAN | 0.99 | no |
  | punishment DAN | 0.60 | no |
- Generalist: validation reward rose from 0.50 (base) to 0.965 at iteration 30. The top 3 checkpoints (iterations 30, 27, 24) are in `models/rl_base/`. Validation gain 0.465 vs training gain 0.497 (last 5 iterations).
- Test, generalist_top1, response kept vs base with 95% CI:
  - looming ×10.9 [9.4, 13.1]
  - female fly −0.17 → 3.96 Hz
  - vinegar ×1.90 [1.83, 1.96]
  - LC4 escape ×1.28 [1.23, 1.36]
  - CO₂ avoidance ×0.28 [0.19, 0.35]
  - courtship song ×0.71 [0.63, 0.79]
  - backward walk ×2.10 [1.56, 3.76]
- The random control (same deviation, random direction) kept every unseen task (CO₂ ×0.98, song ×1.25). Unseen mean retention:

  | Model | Unseen mean retention |
  |---|---|
  | generalist | 1.09 |
  | random control | 0.98 |
  | looming specialist | 1.54 |
  | vinegar specialist | 0.81 |
  | female fly specialist | 0.45 |

  The female fly specialist silences CO₂ avoidance (×0.00), so the CO₂ loss follows the female fly direction.
- Pre-stated generalization criteria for the generalist:

  | Criterion | Result |
  |---|---|
  | unseen mean retention ≥ 0.9 | met |
  | all activity checks pass | met |
  | validation gain ≥ half of training gain | met |
  | beats the random control on unseen mean retention | met |
  | every unseen task's CI reaches 0.8 | not met (CO₂ avoidance, courtship song) |

  So the generalist does not preserve every unseen behaviour. With a cap of 1 the reward has no upper bound on the trained tasks, which is why looming overshoots ×10.
- Commands:

  ```bash
  python3 scripts/rl_base_weights.py readiness --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --n-jobs <N> --out-dir outputs/readiness
  python3 scripts/rl_base_weights.py train --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --n-jobs <N> --out-dir outputs/generalist --name generalist
  python3 scripts/rl_base_weights.py train --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --n-jobs <N> --tasks <task> --name specialist_<task> --out-dir outputs/specialist_<task>
  python3 scripts/rl_base_weights.py test --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --n-jobs <N> --models <6 model files> --out-dir outputs/test
  python3 scripts/plot_rl_base.py --train outputs/rl_base/generalist --test outputs/rl_base/test --out docs/rl-base
  ```

- Outputs: `models/rl_base/` holds generalist_top{1,2,3}.json and README.md. `docs/rl-base/` holds the figures, test_summary.csv, test_report.json, readiness.csv, and the generalist's train report and blocks.
- Commits: 901cad5 (code) and this results commit.

## 2026-12-13 — Weight-gain RL v2 pilot: matched band reward, cross-talk and do-no-harm terms

- Why: the v1 generalist overshot looming (×10.9) and vinegar (×1.9). Its targets were the base response at drive ×1.0, but training drives ranged ×0.8–1.2, and untuned looming rises steeply in that range (about 1 Hz at ×0.85 to 45 Hz at ×1.15), so the learner made the escape path more excitable. The reward also had no penalty for overshoot.
- Changes in `scripts/rl_base_weights.py`:
  - Matched targets: each candidate is compared with the untuned graph on the same drives and seeds.
  - Band credit, 1 − min(log2 distance to the band, 4) with ε 0.5 Hz:
    - trained tasks: band 1.0–1.5 × base, upper edge at least base + 1 Hz
    - female fly: absolute band 3–10 Hz
    - held-out validation tasks: keep band 0.8–1.25 × base
  - Tasks combine by soft minimum (τ 0.5).
  - Cross-talk penalty, weight 0.5: under each trained stimulus, the rise in each other trained readout, normalised by that readout's own response and summed over pairs.
  - Do-no-harm penalty, weight 2.0, on blank trials: the mean over neuron groups of at least 20 cells (task cells excluded) of |log2((rate + 1)/(base + 1))|, capped at 2.
  - Groups: escape (DNp01) and approach (DNa02, pIP10) readouts are split. Middle-stage groups are added: AOTU/TuTuA, PVLP, LAL/PS steering, LH, vinegar uPNs, and antennal-lobe LNs. That gives 46 groups and 618 blocks; the 380 trainable blocks cover 100% of synapses.
  - Learner: 62 antithetic candidates, σ 0.2 → 0.05 and lr 0.03 → 0.01 (cosine), 2 seeds and 2 stratified drives per task (one from ×0.8–1.0, one from ×1.0–1.2).
  - Validation: trained tasks at ×0.7 and ×1.3, plus LC4 escape and backward walk at ×1.0. CO₂ avoidance, courtship song, reward DAN and punishment DAN are seen only by `test`.
  - One blank run is shared by every task and drive of a (graph, seed). A test checks that the fast path matches `run_experiment`.
- Tests: `python3 -m pytest -q -x` → 248 passed.
- Pilot: 15 iterations on MaleCNS. All 930 candidate evaluations passed the activity check.
  - Policy mean at iteration 15: looming 1.27 × base, female fly 5.3 Hz (base 0.25), vinegar 1.18 × base.
  - Validation reward rose from −1.01 to −0.82 (iteration 9), then fell to −1.05: female fly credit kept rising (−1.81 → −0.70) while backward walk fell (−0.13 → −1.54). The top 3 are iterations 9, 12 and 6.
- Test, 8 held-out seeds, response kept vs base (female fly in Hz):

  | Task | pilot top1 | pilot top2 | pilot top3 | v1 generalist | random, same size |
  |---|---|---|---|---|---|
  | looming (band 1–1.5) | 1.87 | 1.74 | 1.47 | 10.91 | 2.75 |
  | female fly (band 3–10 Hz) | 2.88 Hz | 4.67 Hz | 1.92 Hz | 3.96 Hz | −0.17 Hz |
  | vinegar (band 1–1.5) | 1.14 | 1.16 | 1.07 | 1.90 | 1.01 |
  | LC4 escape (validation) | 0.93 | 0.91 | 0.93 | 1.28 | 0.97 |
  | backward walk (validation) | 0.22 | 0.16 | 0.18 | 2.10 | 2.92 |
  | CO₂ avoidance (test only) | 0.38 | 0.35 | 0.44 | 0.28 | 0.64 |
  | courtship song (test only) | 0.93 | 0.87 | 1.00 | 0.71 | 0.89 |
  | largest cross-talk rise (Hz) | 0.75 | 0.38 | 0.00 | 0.42 | 0.25 |
  | blank-trial change | 0.073 | 0.074 | 0.062 | 0.131 | 0.111 |

  All activity checks pass. Reward DAN and punishment DAN have base responses under 1 Hz and are not scored.
- Pre-stated pilot criteria: vinegar in band (all three), song kept (all three) and the activity checks are met. Looming in band (top3 only), female fly in band (top2 only), CO₂ kept (none) and beating the random control (none) are not met. No model meets every criterion.
- Ablation of pilot_top1 (4 readiness seeds, drive ×1.0; some of its gains reset to ×1):

  | Task | full | pathway blocks only | region→region blocks only | cb_intrinsic→cb_intrinsic reset | antennal-lobe blocks reset |
  |---|---|---|---|---|---|
  | CO₂ avoidance | 0.40 | 0.40 | 0.92 | 0.44 | 0.83 |
  | vinegar | 1.16 | 1.14 | 1.01 | 1.11 | 0.99 |
  | courtship song | 0.79 | 1.07 | 0.84 | 1.01 | 0.77 |
  | backward walk | 0.04 | 0.60 | 0.32 | 0.12 | 0.20 |
  | looming | 1.81 | 1.69 | 1.20 | 1.44 | 1.79 |
  | female fly (Hz, base 0.08) | 4.25 | 2.25 | 0.42 | 3.42 | 3.42 |

  - The vinegar gain and the CO₂ loss come from the same antennal-lobe blocks (ORN, uPN and LN groups shared across glomeruli).
  - The song loss comes from the single cb_intrinsic→cb_intrinsic block (17% of synapses).
  - Backward walk drops under every partial model.
  - The blank-trial do-no-harm term cannot see any of these, because they are evoked responses.
- Commands:

  ```bash
  python3 scripts/rl_base_weights.py train --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --name pilot --iterations 15 --val-every 3 --out-dir outputs/pilot_v2
  python3 scripts/rl_base_weights.py test --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --models <pilot top1-3, v1 generalist_top1> --out-dir outputs/pilot_v2_test
  python3 scripts/plot_rl_base.py --train outputs/rl_base/pilot_v2 --test outputs/rl_base/pilot_v2_test --model pilot_top1 --out docs/rl-base/pilot-v2
  ```

- Outputs: figures in `docs/rl-base/pilot-v2/`. The pilot models stay out of `models/rl_base/` (which still holds the v1 top 3) until a version meets the criteria.

## 2026-12-14 — Random < native < RL: the RL-tuned brain against the main experiment's shuffles (pre-stated)

- Request: compare three conditions measured the same way, without training RL on any shuffled graph:
  - random: shuffled wirings
  - native: the untuned MaleCNS brain
  - RL: native wiring with RL-learned weight gains

  The hypothesis is random < native < RL.
- Design (`scripts/rl_vs_shuffle.py`; written before any result):
  - **Random** is the confirmatory main-experiment wiring run (run A: seed 20261213, rung 5 radius 20,000, 5,000 draws per rung, 2 seeds). Trained-task responses are read from its `trials.csv`; nothing is re-simulated. Rungs 1–2 have no valid draws there, so p = 1, as in the main experiment.
  - **Untrained tasks on random:** draws 0–99 of rungs 3–5 are rebuilt with the runner's hub and draw rule. Every fingerprint must equal run A's `scores.csv`. They run LC4 escape, backward walk, CO₂ avoidance and courtship song on run A's seed rule.
  - **Native and RL:**
    - 32 seeds from the runner's native rule; seeds 0–1 are run A's own native seeds, so native must reproduce run A there.
    - All 7 tasks.
    - Activity check against native at the same task and seed: whole brain plus every region of ≥ 200 cells.
  - **RL models:** primary `pilot_top1`, the v2 validation-best model, fixed before any result. Secondary: `pilot_top2`, `pilot_top3` and the v1 `generalist_top1`.
  - **Metrics:**
    - looming, vinegar and female responses (Hz);
    - H1 = mean of looming and vinegar (the main experiment's score);
    - task performance P = mean band credit of the three trained tasks, with bands on native (looming and vinegar 1–1.5×, female 3–10 Hz); P is what RL optimizes;
    - untrained-task retention against native.
  - **Tests:**
    - random vs native: `test_wiring_null` (Holm over 5 rungs, invalid draws count as exceedances) with π (Clopper–Pearson) and Glass's Δ;
    - native vs RL: one-sided paired sign-flip on the 32 seeds plus a bootstrap CI;
    - RL's π among the shuffles (descriptive);
    - "random < native < RL" holds at a rung when random < native is Holm-significant and native < RL has p ≤ 0.05 with a CI above 0.
- Pre-stated expectations (from run A and the pilot test):
  - H1: random < native at rung 5 only (rung 4 borderline at π 1.9%, rung 3 not at 14.9%).
  - RL above native on H1 and P. P rises through female (pilot test 2.9 vs −0.2 Hz). Looming overshoots to about 1.9×, so looming credit falls below native's.
  - RL below native on CO₂ and backward walk.
- Tests: `tests/test_rl_vs_shuffle.py`:
  - the seed rule equals the runner's and gives run A's native seeds;
  - rebuilt draws equal `run_sweep`'s fingerprints;
  - Clopper–Pearson reproduces run A's intervals;
  - sign-flip, P, `compare` verdicts and the CLI.

  `python3 -m pytest -q -x` → 254 passed.
- Results (primary RL model `pilot_top1`; native and RL: 32 seeds; random: 5,000 run A draws per rung):
  - Reproduction:
    - native on run A's seeds equals run A's native responses (largest difference 1.8×10⁻⁹ Hz);
    - every recorded run A seed follows the runner's rule;
    - the H1 Holm p-values equal run A's report (0.448, 0.076, 0.001);
    - all 300 rebuilt draws match run A's fingerprints;
    - every native, RL and shuffle run passed the activity check.
  - Ordering verdicts. A cell reads "random < native" when native beats the rung's shuffles (π = share of shuffles ≥ native, Holm p in brackets). "native < RL" always held, with paired p = 0.0001 for every metric.

    | Metric | Rung 3 | Rung 4 | Rung 5 | RL − native (95% CI) |
    |---|---|---|---|---|
    | task performance P | **yes**, π 0.70% (0.022) | **yes**, π 0.30% (0.013) | **yes**, π 0% (0.001) | +0.63 [0.48, 0.77] |
    | H1 | no, π 14.9% | no, π 1.9% (0.076) | **yes**, π 0% (0.001) | +4.4 Hz [3.6, 5.2] |
    | looming | no, π 16.5% | no, π 2.2% | **yes**, π 0% | +8.4 Hz [6.9, 9.9] |
    | vinegar | **yes**, π 0% | **yes**, π 0% | no, π 2.0% (0.061) | +0.39 Hz [0.36, 0.42] |
    | female fly | no, π 81% | no, π 89% | no, π 99.7% | +2.8 Hz [2.1, 3.6] |

  - "random < native < RL" therefore holds for task performance P at all three rungs, for looming and H1 at rung 5, and for vinegar at rungs 3–4.
    - Female fly: native (0.05 Hz) responds no more than the shuffles, so the chain is random ≈ native < RL.
    - The P result partly reflects its definition: the looming and vinegar bands start at native's level, and P is RL's training objective.
  - RL among the shuffles:
    - P: `pilot_top1` beats all 15,000.
    - H1: 8.5% of rung 3, 0.6% of rung 4 and 0% of rung 5 shuffles respond at least as strongly.
    - Female fly: 4.1%, 4.0% and 0.04%.
  - Other RL models:
    - `pilot_top2` has the best P (+0.75 over native).
    - The v1 `generalist_top1` has H1 73 Hz (looming 142 Hz, 9.7× native) but P below native (−0.26; p = 0.999): a larger response is not better task performance.
  - Untrained tasks (response ÷ native, median over 100 draws for shuffles; share of draws within 0.8–1.25×):

    | Task | Rung 3 | Rung 4 | Rung 5 | RL `pilot_top1` (95% CI) |
    |---|---|---|---|---|
    | LC4 escape | 0.73 (30%) | 1.13 (87%) | 0.93 (79%) | 0.92 [0.89, 0.94] |
    | backward walk | 6.3 (2%) | 11.7 (0%) | 8.1 (0%) | 0.19 [0.11, 0.28] |
    | CO₂ avoidance | 10.8 (0%) | 6.1 (0%) | 1.27 (40%) | 0.39 [0.36, 0.42] |
    | courtship song | 0.07 (3%) | 0.85 (25%) | 0.80 (37%) | 0.80 [0.74, 0.88] |

    - Shuffling mostly *over*-drives untrained pathways: backward walk is 6–12× native at every rung, and CO₂ is 6–11× at rungs 3–4. RL lowers CO₂ and backward walk instead.
    - Measured as distance from native (|log2 ratio|), RL is closer than the median shuffle on 10 of the 12 task × rung comparisons. The exceptions are CO₂ at rung 5 and LC4 at rung 5.
    - On untrained tasks the order is random < RL < native.
  - Pre-stated expectations:
    - H1 random < native at rung 5 only: confirmed.
    - RL above native on H1 and P: confirmed.
    - RL below native on CO₂ and backward walk: confirmed.
    - Looming credit below native's: **not** confirmed. RL's per-seed looming credit is 0.84 vs native's 0.79, because native falls below its own mean on half the seeds.
- Commands:

  ```bash
  python3 scripts/rl_vs_shuffle.py evaluate --main-run <run A wiring folder> --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --models <pilot_top1-3, generalist_top1> --n-seeds 32 --out-dir outputs/rl_vs_shuffle
  python3 scripts/rl_vs_shuffle.py shuffles --main-run <run A wiring folder> --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --rung <rung> --draws 0 100 --out-dir outputs/rl_vs_shuffle
  python3 scripts/rl_vs_shuffle.py compare --main-run <run A wiring folder> --out-dir outputs/rl_vs_shuffle --primary pilot_top1
  python3 scripts/plot_rl_vs_shuffle.py --run outputs/rl_base/rl_vs_shuffle --out docs/rl-base/vs-shuffle
  ```

- Outputs: `docs/rl-base/vs-shuffle/` holds the two figures and the ordering, random_vs_native, native_vs_rl, rl_among_random and untrained tables. `python3 -m pytest -q -x` → 254 passed.

## 2026-12-14 — RL vs native as a rank test, and one performance scale for every condition

- Request:
  - test RL against native the same way native was tested against the shuffles;
  - then put every rung, native and RL on one scale for the three tasks.
- **Rank test** (`rl_vs_shuffle.py reweight`):
  - Native was ranked among random *wirings*. RL is ranked among random *weightings* of the native wiring.
  - Each weighting is a random direction scaled to RL's synapse-weighted mean |log2 gain| (`pilot_top1`, 0.0937; `rl_base_weights.random_control`). There are 199 weightings; each runs the three trained tasks on 2 seeds with the main run's seed rule ("random_weights" as its rung).
  - RL's 2-seed value (the main run's native seeds) is ranked: p = (1 + k)/(n + 1), with invalid draws counting as exceedances.
  - Holm over the family {looming, vinegar, female fly, overall efficiency E}, with Clopper–Pearson π and Glass's Δ.
  - The paired 32-seed native vs RL tests now carry Holm over the same family, Glass's Δ (difference / native SD) and dz.
- **Efficiency scale:** per task, the share of the target reached, 2^(credit − 1).
  - 100% inside the band.
  - (x + 0.5 Hz)/(low edge + 0.5 Hz) below it.
  - (high edge + 0.5 Hz)/(x + 0.5 Hz) above it, so overshoot counts as a miss.
  - Floor 2⁻⁴ = 6.25%.
  - E is the mean over the three tasks. Bands are those of P (looming and vinegar 1–1.5× native's mean, female 3–10 Hz), so native is at 100% on looming and vinegar by construction.
  - Rungs with no valid draw score 0, as the main experiment counts them.
- **Results:** all 1,194 random-weight runs passed the activity check.

  | Test (RL = `pilot_top1`) | Looming | Vinegar | Female fly | Overall E |
  |---|---|---|---|---|
  | vs native, paired over 32 seeds: difference | +8.4 Hz | +0.39 Hz | +2.8 Hz | +0.19 |
  | Holm p; Glass's Δ | 0.0004; 1.9 | 0.0004; 5.0 | 0.0004; 6.8 | 0.0004; 3.2 |
  | vs 199 random weight changes of RL's size: share ≥ RL | 31% | 32% | 1.0% | 0.5% |
  | Holm p; Glass's Δ | 0.63; 0.34 | 0.63; 0.27 | **0.045**; 3.1 | **0.040**; 2.1 |

  - RL beats native on every task.
  - Against random weight changes of the same size, RL wins only on female fly and on overall efficiency. Random changes raise looming and vinegar as often as RL does.
  - Exploratory (post hoc) per-task efficiency vs random weights:
    - looming: 24% of random changes are at least as efficient (p = 0.24);
    - vinegar: almost every graph reaches the target, so there's no difference;
    - female fly: 1% (p = 0.015).
  - Random changes put looming in its band only 15% of the time (49% below, 36% above).
- **Scale** (share of the target reached; shuffles and random weights: median of draws; native and RL: all-seed mean):

  | Condition | Looming | Vinegar | Female fly | Overall |
  |---|---|---|---|---|
  | rung 1 (full shuffle) | fails | fails | fails | 0% |
  | rung 2 (sign shuffle) | fails | fails | fails | 0% |
  | rung 3 (degree) | 6% | 26% | 14% | 17% |
  | rung 4 (region) | 6% | 38% | 14% | 20% |
  | rung 5 (spatial) | 6% | 78% | 14% | 33% |
  | random weight changes | 67% | 100% | 14% | 60% |
  | native | 100% | 100% | 16% | 72% |
  | RL `pilot_top1` | 95% | 100% | 96% | 97% |
  | RL `pilot_top2` / `pilot_top3` / v1 `generalist_top1` | 99% / 100% / 16% | 100% / 100% / 80% | 100% / 66% / 100% | 100% / 89% / 65% |

  - Overall order: rungs 1–2 < rung 3 < rung 4 < rung 5 < random weights < native < RL.
  - The median shuffle at every swap rung has no looming response (6% = the floor).
  - Native's shortfall is female fly alone, and that is where RL's gain comes from.
- Commands:

  ```bash
  python3 scripts/rl_vs_shuffle.py reweight --main-run <run A wiring folder> --data-dir <input> --drive-calibration config/malecns_drive_calibration.json --models <pilot_top1> --n-draws 199 --out-dir outputs/rl_vs_shuffle
  ```

  Then `compare` and `plot_rl_vs_shuffle.py` as above. `python3 -m pytest -q -x` → 254 passed.

## 2026-12-14 — Results branch, full recompute and real-vs-simulated validation (`results/malecns-2026-12`)

- Request: put everything needed to re-run the simulations on one new results branch (code, MaleCNS input, calibration, Slurm commands without personal details, results, RL, report), leave the other branches as they are, recompute the manuscript, and expand the real-versus-simulated appendix.
- Branch contents: see `REPRODUCE.md`. MaleCNS input files are in Git LFS with `input/SHA256SUMS` (all four verified). RL code, docs, models and outputs are taken from `e35009e`, with cluster paths removed from the reports. `hpc/slurm/` holds the Slurm guide and the 67-command log, with personal details replaced by placeholders.
- Recompute: both power studies were rerun from the stored per-graph tables. Every value is identical (largest numeric difference 0.0); the earlier-run table gains the `holm_reject` and `relevant` columns. `report/analysis/check_numbers.py` recomputes 75 numbers quoted in `report/main.tex` and finds all of them in the text.
- Real-versus-simulated checks (`report/analysis/real_vs_sim.py`; local, 8 seeds, the calibrated drives, lesion controls drawn with seed 20261213):
  - The local runs reproduce the cluster runs: DNp01 looming 13.7 ± 4.0 Hz (run C 14.6); 97-MBON vinegar 6.77 ± 0.22 Hz (run C 6.66).
  - Transmitter audit: KCs, ORNs, PNs, LPLC2/LC4, LC10a and the descending neurons are cholinergic (+1). The six immunostained MBON types match Aso et al. 2014. DPM is predicted dopaminergic (+1), but in flies it is GABAergic and serotonergic.
  - Firing regime: whole-brain blank mean 11.0 Hz (median 6.7 Hz). Mushroom-body rates are far too high: γKC 35.7 Hz (flies 0.1 Hz), MBON 138 Hz, PPL1 218 Hz, V-glomerulus PN 239 Hz. APL and DPM sit at the 400 Hz ceiling.
  - Looming: DNp01 fires 10.2 ± 3.0 extra spikes per looming trial, whereas the fly GF fires 0–2.
  - Sparseness: 21% of γKCs rise by more than 2 Hz and 31% fire at least one extra spike, versus 6 ± 5% of KCs in flies.
  - γKC-lesion mechanism:
    - Removing only the KC→MBON synapses lowers the MBON response (6.77 → 5.20 Hz).
    - Removing all other KC outputs raises it to 21.8 Hz.
    - Removing MBON→MBON synapses does not remove the paradox (6.20 → 16.6 Hz).
    - With DPM inhibitory, lesion A lowers the MBON response by 74% (5.75 → 1.51 Hz), as in flies.
  - Courtship: LC10a drives the AOTU/TuTuA relay strongly, but DNa02's active inputs are inhibitory (AOTU019, PS049, PS059), so DNa02 stays silent.
- Report: the appendix (E) is rewritten. It now covers 27 graded comparisons (9 agree, 5 partial, 9 disagree, 4 not comparable), the transmitter audit, firing regime, mechanism and courtship relay figures, a table of which conclusions depend on model fidelity, and proposed model revisions. The RL section adds the rank test against 199 random weight changes and the single performance scale. Methods now state the realised input rates (56, 77 and 60 Hz) from the coarse calibration grid. The abstract, discussion, limitations and conclusion are updated.
- `python3 -m pytest -q`: 265 passed.
