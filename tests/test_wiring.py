"""Standalone unit tests for src/connectome/wiring.py (Layer 1B)."""

import ast
import logging
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

from connectome.types import Connectome
from connectome.wiring import (
    REWIRING_MODES,
    apply_lesion,
    make_exchangeable_draws,
    make_matched_random_mask,
    rewire,
    wiring_diagnostics,
    wiring_fingerprint,
)


def _make_rich_connectome(seed: int = 0, with_coords: bool = True) -> Connectome:
    """Build a sparse, unequal-weight, multi-sign, multi-region connectome with self-loops."""
    rng = np.random.default_rng(seed)
    N = 36
    regions = np.array(["MB"] * 12 + ["LH"] * 12 + ["OL"] * 12)
    signs = np.tile(np.array([1, -1, 0], dtype=np.int8), N // 3)
    cell_types = np.array([f"CT_{i % 6}" for i in range(N)])
    neuron_ids = np.arange(1000, 1000 + N, dtype=np.int64)
    sides = np.array(["L" if i % 2 == 0 else "R" for i in range(N)])

    # Cluster coordinates per region, with wide spread inside each region so Rung 5 filters long pairs
    coords = None
    if with_coords:
        centers = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0]], dtype=np.float32)
        coords = np.zeros((N, 3), dtype=np.float32)
        for idx in range(N):
            reg_i = idx // 12
            # Half neurons near cluster core, half far away to create short vs long intra-region pairs
            offset = (2.0 if (idx % 4) < 2 else 18.0) * rng.normal(size=3)
            coords[idx] = centers[reg_i] + offset.astype(np.float32)

    # Construct sparse edges with repeated unequal weights within (weight, src_reg, dst_reg) buckets
    rows, cols, vals = [], [], []
    # Native self-loops across +1, -1, 0 signs
    for i in (0, 1, 2, 12, 13, 14):
        rows.append(i); cols.append(i); vals.append(1.25 if signs[i] >= 0 else -1.25)

    weight_levels = [0.5, 1.5, 2.5]
    occupied = set(zip(rows, cols))
    # Add within-region and cross-region edges favoring short pairs when coords exist
    for src_reg in range(3):
        for dst_reg in range(3):
            if (src_reg + dst_reg) % 2 == 1 and src_reg != dst_reg:
                continue  # keep some region-pairs empty so Rung 3 breaks region map
            src_nodes = list(range(src_reg * 12, (src_reg + 1) * 12))
            dst_nodes = list(range(dst_reg * 12, (dst_reg + 1) * 12))
            for w_base in weight_levels:
                added = 0
                for _ in range(120):
                    if added >= 6:
                        break
                    c = int(rng.choice(src_nodes))
                    r = int(rng.choice(dst_nodes))
                    if r == c or (r, c) in occupied:
                        continue
                    if coords is not None and added < 4 and np.linalg.norm(coords[r] - coords[c]) > 15.0:
                        continue
                    w = w_base if signs[c] == 1 else (-w_base if signs[c] == -1 else 0.75 * w_base)
                    rows.append(r); cols.append(c); vals.append(w)
                    occupied.add((r, c))
                    added += 1

    W = scipy.sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(N, N))
    return Connectome(
        W=W, neuron_ids=neuron_ids, signs=signs, regions=regions,
        cell_types=cell_types, sides=sides, coords=coords, meta={"source": "synthetic_test"},
    )


def _edge_set(conn: Connectome, off_diag_only: bool = False) -> set[tuple[int, int]]:
    coo = conn.W.tocoo()
    return {
        (int(r), int(c))
        for r, c, w in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist())
        if w != 0.0 and (not off_diag_only or r != c)
    }


def test_layer1_boundary_and_no_reference_imports() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "connectome" / "wiring.py"
    text = src.read_text(encoding="utf-8")
    assert "reference" not in text.lower()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("connectome"):
            assert node.module == "connectome.types"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("connectome") or alias.name == "connectome.types"


def test_standard_mode_and_immutability() -> None:
    conn = _make_rich_connectome(seed=1)
    fp0 = wiring_fingerprint(conn)
    out = rewire(conn, "standard", seed=7)
    assert out is not conn
    assert out.meta["mode"] == "standard"
    assert out.meta["source"] == "synthetic_test"
    assert wiring_fingerprint(out) == fp0
    diag = wiring_diagnostics(conn, out)
    assert diag["edge_turnover_fraction"] == 0.0
    assert diag["self_loops_preserved"] is True
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_strength_diff"] == 0.0


def test_unknown_mode_raises() -> None:
    conn = _make_rich_connectome(seed=0)
    with pytest.raises(ValueError, match="Unknown rewiring mode"):
        rewire(conn, "nonexistent_rung", seed=0)


def test_rung1_full_shuffle_occupies_empty_slots_and_keeps_self_loops() -> None:
    conn = _make_rich_connectome(seed=2)
    orig_off = _edge_set(conn, off_diag_only=True)
    r1 = rewire(conn, "rung1_full_shuffle", seed=11)
    r1_same = rewire(conn, "rung1_full_shuffle", seed=11)
    r1_diff = rewire(conn, "rung1_full_shuffle", seed=12)

    assert wiring_fingerprint(r1) == wiring_fingerprint(r1_same)
    assert wiring_fingerprint(r1) != wiring_fingerprint(r1_diff)
    diag = wiring_diagnostics(conn, r1)
    assert diag["nnz_orig"] == diag["nnz_rewired"]
    assert diag["self_loops_preserved"] is True
    assert diag["edge_turnover_fraction"] > 0.0
    # Must occupy previously empty off-diagonal slots
    new_off = _edge_set(r1, off_diag_only=True)
    assert len(new_off - orig_off) > 0
    # Global off-diagonal weight multiset is preserved
    co, cr = conn.W.tocoo(), r1.W.tocoo()
    assert np.array_equal(np.sort(co.data[co.row != co.col]), np.sort(cr.data[cr.row != cr.col]))


def test_rung2_sign_shuffle_preserves_per_sign_multisets_and_slots() -> None:
    conn = _make_rich_connectome(seed=3)
    orig_off = _edge_set(conn, off_diag_only=True)
    r2 = rewire(conn, "rung2_sign_shuffle", seed=21)
    diag = wiring_diagnostics(conn, r2)
    assert diag["nnz_orig"] == diag["nnz_rewired"]
    assert diag["self_loops_preserved"] is True
    assert diag["sign_multiset_preserved"] is True
    assert diag["edge_turnover_fraction"] > 0.0
    new_off = _edge_set(r2, off_diag_only=True)
    assert len(new_off - orig_off) > 0
    # Verify Rung 1 is genuinely looser (breaks per-sign multiset on mixed-sign graphs)
    r1 = rewire(conn, "rung1_full_shuffle", seed=21)
    assert wiring_diagnostics(conn, r1)["sign_multiset_preserved"] is False


def test_rung3_degree_strength_swap_preserves_unequal_weight_margins() -> None:
    conn = _make_rich_connectome(seed=4)
    r3 = rewire(conn, "rung3_degree_strength_swap", seed=31, n_swaps=400)
    diag = wiring_diagnostics(conn, r3)
    assert r3.meta["swaps_attempted"] == 400
    assert r3.meta["swaps_accepted"] > 0
    assert diag["nnz_orig"] == diag["nnz_rewired"]
    assert diag["self_loops_preserved"] is True
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_degree_diff"] == 0
    assert diag["max_in_strength_diff"] < 1e-6
    assert diag["max_out_strength_diff"] < 1e-6
    assert diag["sign_multiset_preserved"] is True
    assert diag["edge_turnover_fraction"] > 0.0
    # Rung 3 can cross region boundaries, breaking macro region-pair counts
    assert diag["region_pair_counts_preserved"] is False


def test_rung4_region_swap_preserves_region_pairs_and_rung3() -> None:
    conn = _make_rich_connectome(seed=5)
    r4 = rewire(conn, "rung4_region_swap", seed=41, n_swaps=400)
    diag = wiring_diagnostics(conn, r4)
    assert r4.meta["swaps_accepted"] > 0
    assert diag["self_loops_preserved"] is True
    assert diag["max_in_degree_diff"] == 0
    assert diag["max_out_degree_diff"] == 0
    assert diag["max_in_strength_diff"] < 1e-6
    assert diag["max_out_strength_diff"] < 1e-6
    assert diag["sign_multiset_preserved"] is True
    assert diag["region_pair_counts_preserved"] is True
    assert diag["edge_turnover_fraction"] > 0.0


def test_rung5_spatial_swap_requires_coords_and_enforces_radius() -> None:
    no_coords = _make_rich_connectome(seed=6, with_coords=False)
    with pytest.raises(ValueError, match="coords"):
        rewire(no_coords, "rung5_spatial_swap", seed=0)

    conn = _make_rich_connectome(seed=6, with_coords=True)
    # Default radius (None)
    r5_auto = rewire(conn, "rung5_spatial_swap", seed=51, n_swaps=500)
    assert "radius" in r5_auto.meta and r5_auto.meta["radius"] > 0.0
    diag_auto = wiring_diagnostics(conn, r5_auto)
    assert diag_auto["region_pair_counts_preserved"] is True
    assert diag_auto["max_in_degree_diff"] == 0
    assert diag_auto["max_out_degree_diff"] == 0
    assert diag_auto["max_in_strength_diff"] < 1e-6
    assert diag_auto["max_out_strength_diff"] < 1e-6

    # Tight explicit radius blocks long-distance swaps while permitting short swaps
    radius = 25.0
    r5 = rewire(conn, "rung5_spatial_swap", seed=52, radius=radius, n_swaps=800)
    assert r5.meta["swaps_accepted"] > 0
    diag = wiring_diagnostics(conn, r5)
    assert diag["region_pair_counts_preserved"] is True
    assert diag["max_in_strength_diff"] < 1e-6
    assert diag["max_out_strength_diff"] < 1e-6
    added_edges = _edge_set(r5, off_diag_only=True) - _edge_set(conn, off_diag_only=True)
    assert len(added_edges) > 0
    for r, c in added_edges:
        dist = float(np.linalg.norm(conn.coords[r] - conn.coords[c]))
        assert dist <= radius + 1e-6


def test_exchangeable_draws_determinism_and_non_degeneracy() -> None:
    conn = _make_rich_connectome(seed=7)
    with pytest.raises(ValueError, match="n_draws"):
        make_exchangeable_draws(conn, "rung1_full_shuffle", n_draws=0)

    for mode in REWIRING_MODES:
        kw = {"n_swaps": 150} if "swap" in mode else {}
        d1 = make_exchangeable_draws(conn, mode, n_draws=4, seed=99, **kw)
        d2 = make_exchangeable_draws(conn, mode, n_draws=4, seed=99, **kw)
        assert len(d1) == 4
        assert [wiring_fingerprint(x) for x in d1] == [wiring_fingerprint(x) for x in d2]
        if mode == "rung5_spatial_swap":
            assert len({x.meta["radius"] for x in d1}) == 1
        if mode != "standard":
            assert len({wiring_fingerprint(x) for x in d1}) > 1

    # Verify exchangeability rank distribution under Rung 3 stationary null is non-degenerate
    g_null = rewire(conn, "rung3_degree_strength_swap", seed=10, n_swaps=400)
    ranks = []
    for s in range(15):
        draws = make_exchangeable_draws(g_null, "rung3_degree_strength_swap", n_draws=9, seed=s, n_swaps=200)
        stat = lambda g: float((g.W @ g.W).diagonal().sum())
        t0, ts = stat(g_null), [stat(d) for d in draws]
        ranks.append(sum(tb >= t0 for tb in ts))
    assert len(set(ranks)) >= 3


def test_apply_lesion_modes_and_whole_wiring_first_order() -> None:
    conn = _make_rich_connectome(seed=8)
    N = conn.W.shape[0]
    mask = np.zeros(N, dtype=bool)
    mask[[0, 1, 2, 12, 13]] = True

    with pytest.raises(ValueError, match="mask"):
        apply_lesion(conn, np.array([1, 0] * (N // 2), dtype=np.int64))
    with pytest.raises(ValueError, match="mode"):
        apply_lesion(conn, mask, mode="invalid")

    l_out = apply_lesion(conn, mask, mode="outgoing")
    l_in = apply_lesion(conn, mask, mode="incoming")
    l_both = apply_lesion(conn, mask, mode="both")
    assert np.all(l_out.W.toarray()[:, mask] == 0.0)
    assert np.all(l_in.W.toarray()[mask, :] == 0.0)
    assert np.all(l_both.W.toarray()[:, mask] == 0.0) and np.all(l_both.W.toarray()[mask, :] == 0.0)
    assert 0.0 not in l_both.W.data

    # Whole-wiring-first: rewire -> apply_lesion preserves lesion zeroing on rewired graph
    rew_then_les = apply_lesion(rewire(conn, "rung3_degree_strength_swap", seed=3, n_swaps=200), mask, mode="outgoing")
    assert np.all(rew_then_les.W.toarray()[:, mask] == 0.0)
    # Rewiring AFTER lesioning would re-populate masked columns via Rung 1
    les_then_r1 = rewire(apply_lesion(conn, mask, mode="outgoing"), "rung1_full_shuffle", seed=3)
    assert np.any(les_then_r1.W.toarray()[:, mask] != 0.0)


def test_make_matched_random_mask_stratification_and_fallback() -> None:
    conn = _make_rich_connectome(seed=9)
    N = conn.W.shape[0]
    with pytest.raises(ValueError, match="target_mask"):
        make_matched_random_mask(conn, np.ones(N - 1, dtype=bool))

    assert not np.any(make_matched_random_mask(conn, np.zeros(N, dtype=bool)))
    assert np.all(make_matched_random_mask(conn, np.ones(N, dtype=bool)))

    target = np.zeros(N, dtype=bool)
    target[[0, 1, 12, 13, 24]] = True
    m1 = make_matched_random_mask(conn, target, seed=42)
    m2 = make_matched_random_mask(conn, target, seed=42)
    assert np.array_equal(m1, m2)
    assert m1.dtype == np.bool_ and m1.shape == (N,)
    assert int(m1.sum()) == int(target.sum())
    assert not np.any(m1 & target)
    # Region counts match when enough non-target neurons exist in each region
    for reg in ("MB", "LH", "OL"):
        assert int(np.sum(m1 & (conn.regions == reg))) == int(np.sum(target & (conn.regions == reg)))

    # Fallback when an entire region is targeted (0 available non-target neurons in MB)
    full_mb = conn.regions == "MB"
    m_fb = make_matched_random_mask(conn, full_mb, seed=7)
    assert int(m_fb.sum()) == int(full_mb.sum())
    assert not np.any(m_fb & full_mb)
    # Fallback when >50% of neurons are targeted (must still match exact target count)
    majority = conn.regions != "OL"
    m_maj = make_matched_random_mask(conn, majority, seed=8)
    assert int(m_maj.sum()) == int(majority.sum())


def test_logging_and_diagnostics_keys(caplog: pytest.LogCaptureFixture) -> None:
    conn = _make_rich_connectome(seed=10)
    with caplog.at_level(logging.DEBUG, logger="connectome.wiring"):
        r5 = rewire(conn, "rung5_spatial_swap", seed=1, n_swaps=50)
        _ = make_exchangeable_draws(conn, "rung3_degree_strength_swap", n_draws=2, seed=1, n_swaps=20)
        mask = np.zeros(conn.W.shape[0], dtype=bool)
        mask[:3] = True
        _ = apply_lesion(r5, mask, mode="both")
        _ = make_matched_random_mask(conn, mask, seed=1)

    msgs = [rec.getMessage() for rec in caplog.records]
    assert any("rewire mode=rung5_spatial_swap" in m and "fp=" in m for m in msgs)
    assert any("bucket_swaps:" in m and "radius=" in m for m in msgs)
    assert any("apply_lesion mode=both" in m and "edges_removed=" in m for m in msgs)
    assert any("make_exchangeable_draws" in m for m in msgs)
    assert any("make_matched_random_mask" in m for m in msgs)

    diag = wiring_diagnostics(conn, r5)
    expected_keys = {
        "nnz_orig", "nnz_rewired", "self_loops_preserved",
        "max_in_degree_diff", "max_out_degree_diff",
        "max_in_strength_diff", "max_out_strength_diff",
        "sign_multiset_preserved", "region_pair_counts_preserved",
        "edge_turnover_fraction", "fingerprint",
    }
    assert set(diag.keys()) == expected_keys
    assert len(diag["fingerprint"]) == 64
