"""Unit tests on toy graphs: promised invariants, reproducibility, scope, I/O, extensibility."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")       # the swap kernel needs numba; skip (not error) where it is not installed

from wiring import KINDS, Connectome, ShuffleCheckError, Wiring, register, shuffle_wiring  # noqa: E402
from wiring.checks import INVARIANTS, Edges  # noqa: E402


def make_toy(n=80, p=0.12, seed=0, inhibitory=0.3, autapses=3) -> Connectome:
    """Random directed graph with heavy-tailed counts, a few autapses, E/I signs and four flows."""
    rng = np.random.default_rng(seed)
    mask = rng.random((n, n)) < p
    np.fill_diagonal(mask, False)
    pre, post = np.nonzero(mask)
    loops = rng.choice(n, autapses, replace=False)
    pre, post = np.r_[pre, loops], np.r_[post, loops]
    count = np.minimum(rng.zipf(2.2, len(pre)), 40)
    sign = np.where(rng.random(n) < inhibitory, -1, 1)
    flow = rng.integers(0, 4, n)
    neurons = pd.DataFrame({"bodyId": np.arange(1000, 1000 + n),
                            "type": rng.choice(["A", "B", "C", "D", "E"], n),
                            "superclass": rng.choice(["cb_intrinsic", "vnc_motor", "ol_sensory"], n)})
    return Connectome.from_arrays(pre, post, count, sign, flow, body_ids=np.arange(1000, 1000 + n),
                                  neurons=neurons)


@pytest.fixture(scope="session")
def toy():
    return make_toy()


SIX = ["native", "full", "sign", "within_neuron", "degree", "region"]


def test_six_kinds_registered():
    assert set(SIX) <= set(KINDS)


@pytest.mark.parametrize("kind", SIX)
@pytest.mark.parametrize("draw", [0, 1, 2])
def test_every_draw_passes_its_checks(toy, kind, draw):
    w = shuffle_wiring(toy, kind, seed=3, draw=draw)
    assert w.meta["checks_passed"] is True
    assert w.W.shape == (toy.n, toy.n) and w.W.nnz == toy.n_edges


def _strengths(W):
    Wd = W.toarray()
    return np.abs(Wd).sum(1), np.clip(Wd, 0, None).sum(0), np.clip(-Wd, 0, None).sum(0)


@pytest.mark.parametrize("kind", ["within_neuron", "degree", "region"])
def test_out_strength_kept_by_matrix(toy, kind):
    nat = shuffle_wiring(toy, "native").W
    new = shuffle_wiring(toy, kind, draw=1).W
    assert np.array_equal(_strengths(nat)[0], _strengths(new)[0])


@pytest.mark.parametrize("kind", ["degree", "region"])
def test_exc_and_inh_input_kept_by_matrix(toy, kind):
    nat, new = _strengths(shuffle_wiring(toy, "native").W), _strengths(shuffle_wiring(toy, kind, draw=1).W)
    assert np.array_equal(nat[1], new[1]) and np.array_equal(nat[2], new[2])


def test_region_keeps_flow_pairs_degree_does_not_have_to(toy):
    g = toy.flow
    def pair_mass(W):
        c = W.tocoo()
        m = np.zeros((4, 4))
        np.add.at(m, (g[c.row], g[c.col]), np.abs(c.data))
        return m
    nat = pair_mass(shuffle_wiring(toy, "native").W)
    assert np.array_equal(nat, pair_mass(shuffle_wiring(toy, "region", draw=0).W))
    assert not np.array_equal(nat, pair_mass(shuffle_wiring(toy, "degree", draw=0).W))


@pytest.mark.parametrize("kind", ["sign", "within_neuron", "degree", "region"])
def test_dale_kept(toy, kind):
    c = shuffle_wiring(toy, kind, draw=2).W.tocoo()
    assert np.all(np.sign(c.data) == toy.sign[c.row])


def test_full_breaks_dale_on_purpose(toy):
    c = shuffle_wiring(toy, "full", draw=0).W.tocoo()
    assert np.any(np.sign(c.data) != toy.sign[c.row])


@pytest.mark.parametrize("kind", SIX[1:])
def test_reproducible_and_draws_differ(toy, kind):
    a = shuffle_wiring(toy, kind, seed=0, draw=5).W
    b = shuffle_wiring(toy, kind, seed=0, draw=5).W
    c = shuffle_wiring(toy, kind, seed=0, draw=6).W
    assert (a != b).nnz == 0
    assert (a != c).nnz > 0
    assert shuffle_wiring(toy, kind, seed=0, draw=5).meta["changed"]["all"]["edges_frac"] > 0


@pytest.mark.parametrize("kind", SIX)
def test_changed_report_matches_the_matrix(toy, kind):
    w = shuffle_wiring(toy, kind, draw=4)
    same = np.asarray(w.W[toy.pre, toy.post]).ravel() == toy.weight
    assert w.meta["changed"]["all"]["edges_frac"] == round(float((~same).mean()), 4)


def test_relabelling_equal_edges_is_not_change():
    """Two equal edges from one source swapping slots leave W unchanged: report 0 change."""
    con = Connectome.from_arrays([0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1], [1] * 6, [1, 1, 1], [0, 0, 0])
    nat = shuffle_wiring(con, "native").W
    for d in range(5):
        w = shuffle_wiring(con, "degree", draw=d, sweeps=5)
        if (w.W != nat).nnz == 0:
            assert w.meta["changed"]["all"]["edges_frac"] == 0


def test_native_arrays_are_protected(toy):
    @register("test_mutates", preserves=("identical",))
    def mutates(con, ctx):
        con.post[:2] = con.post[1::-1]
        return con.pre, con.post, con.weight
    try:
        with pytest.raises(ValueError, match="read-only"):
            shuffle_wiring(toy, "test_mutates")
    finally:
        KINDS.pop("test_mutates")


def test_malformed_output_is_rejected(toy):
    @register("test_float", preserves=("identical",))
    def floats(con, ctx):
        return con.pre, con.post, con.weight + 0.5
    try:
        with pytest.raises(ShuffleCheckError, match="non-integer"):
            shuffle_wiring(toy, "test_float")
    finally:
        KINDS.pop("test_float")


def test_bad_parameters(toy):
    with pytest.raises(ValueError):
        shuffle_wiring(toy, "degree", sweeps=-1)
    with pytest.raises(ValueError):
        shuffle_wiring(toy, "degree", sweeps=float("nan"))
    with pytest.raises(TypeError):
        shuffle_wiring(toy, "sign", draw=1.5)
    assert shuffle_wiring(toy, "sign", draw=np.int64(2)).draw == 2


def test_autapses_frozen(toy):
    loops = toy.pre == toy.post
    for kind in SIX:
        W = shuffle_wiring(toy, kind, draw=1).W
        assert np.array_equal(W[toy.pre[loops], toy.post[loops]].A1, toy.weight[loops])


@pytest.mark.parametrize("kind", SIX[1:])
def test_scope_leaves_outside_native(toy, kind):
    scope = {"pre": {"type": ["A", "B"]}}
    inside = toy.edge_mask(**scope)
    w = shuffle_wiring(toy, kind, draw=0, scope=scope)
    out = ~inside
    assert np.array_equal(w.W[toy.pre[out], toy.post[out]].A1, toy.weight[out])
    assert w.meta["movable_edges"] == int((inside & (toy.pre != toy.post)).sum())


def test_region_by_superclass(toy):
    w = shuffle_wiring(toy, "region", draw=0, group="superclass")
    assert w.meta["checks_passed"] and w.params["group"] == "superclass"


def test_checks_catch_a_violation(toy):
    nat = shuffle_wiring(toy, "native")
    c = nat.W.tocoo()
    order = np.lexsort((c.col, c.row))
    pre, post, w = c.row[order], c.col[order], c.data[order].copy()
    i, j = np.flatnonzero((pre != pre[0]) & (np.abs(w) != abs(w[0])))[0], 0
    w[[i, j]] = w[[j, i]]                     # move weight between two different sources
    e = Edges(pre.astype(np.int32), post.astype(np.int32), w)
    movable = toy.pre != toy.post
    assert not INVARIANTS["out_multiset"](toy, e, movable, {})
    assert INVARIANTS["count_multiset"](toy, e, movable, {})


def test_failed_check_raises():
    con = make_toy(seed=1)

    @register("test_bad", preserves=("out_multiset",))
    def bad(con, ctx):
        return con.pre, con.post, np.roll(con.weight, 1)
    try:
        with pytest.raises(ShuffleCheckError):
            shuffle_wiring(con, "test_bad")
    finally:
        KINDS.pop("test_bad")


def test_new_kind_plugs_in(toy):
    @register("test_reverse", preserves=("topology", "dale", "out_multiset"))
    def reverse_within(con, ctx):
        """Reverse each neuron's outgoing counts (a deterministic toy method)."""
        w = con.weight.copy()
        for a in np.unique(con.pre):
            idx = np.flatnonzero((con.pre == a) & ctx.movable)
            w[idx] = w[idx[::-1]]
        return con.pre, con.post, w
    try:
        assert shuffle_wiring(toy, "test_reverse").meta["checks_passed"]
    finally:
        KINDS.pop("test_reverse")


def test_unknown_kind_and_bad_args(toy):
    with pytest.raises(KeyError):
        shuffle_wiring(toy, "nope")
    with pytest.raises(ValueError):
        shuffle_wiring(toy, "full", draw=-1)
    with pytest.raises(ValueError):
        shuffle_wiring(toy, "full", scope={"src": None})


def test_orientation_and_sign_reach_the_consumer(tmp_path):
    """One source sends + and - to two targets (possible only under `full`): W keeps both, once."""
    con = Connectome.from_arrays([0, 0, 1], [1, 2, 2], [3, 2, 5], [1, -1, 1], [0, 1, 2])   # 1->2 is -5
    assert con.weight.tolist() == [3, 2, -5]
    e = None
    for d in range(50):                    # find a full draw where neuron 0 sends opposite signs
        w = shuffle_wiring(con, "full", draw=d)
        if w.W[0, 1] * w.W[0, 2] < 0:
            e = w
            break
    assert e is not None
    df = e.edges()
    assert set(zip(df.pre_body, df.post_body)) == {(0, 1), (0, 2), (1, 2)}
    e.save(tmp_path / "w.npz")
    back = Wiring.load(tmp_path / "w.npz")
    assert (back.W != e.W).nnz == 0 and back.kind == "full" and back.draw == e.draw


def test_hub_disk_cache_gives_same_draw(tmp_path):
    from wiring import rewire
    con = make_toy(seed=4)
    a = shuffle_wiring(con, "degree", draw=3, hub_dir=tmp_path).W
    assert len(list(tmp_path.glob("hub_*.npy"))) == 1
    rewire._HUBS.clear()
    w = shuffle_wiring(con, "degree", draw=3, hub_dir=tmp_path)
    assert w.meta["hub_source"] == "disk" and (w.W != a).nnz == 0
    rewire._HUBS.clear()
    assert (shuffle_wiring(con, "degree", draw=3).W != a).nnz == 0


def test_region_group_from_categorical_column_with_missing_labels():
    """Feather / parquet label columns can be categorical with missing values."""
    base = make_toy(seed=2)
    labels = np.random.default_rng(0).choice(["a", "b", None], base.n)
    neurons = base.neurons.drop(columns=["flow", "sign"]).assign(superclass=pd.Categorical(labels))
    con = Connectome.from_arrays(base.pre, base.post, base.count, base.sign, base.flow,
                                 body_ids=base.body_ids, neurons=neurons)
    codes, n_groups = con.group_codes("superclass")
    assert n_groups == 3 and len(codes) == con.n
    assert shuffle_wiring(con, "region", group="superclass").meta["checks_passed"]


def test_scope_accepts_scalar_values_and_names_a_missing_column(toy):
    one_body = float(toy.body_ids[0])
    assert toy.neuron_mask({"bodyId": one_body}).sum() == 1
    assert toy.neuron_mask({"type": None}).sum() == 0
    assert shuffle_wiring(toy, "sign", scope={"pre": {"bodyId": one_body}}).meta["checks_passed"]
    with pytest.raises(ValueError, match="no neuron label column"):
        shuffle_wiring(toy, "sign", scope={"pre": {"typo": "A"}})
    with pytest.raises(ValueError, match="no neuron label column"):
        shuffle_wiring(toy, "region", group="typo")


def test_save_without_suffix_can_be_loaded_by_the_same_name(toy, tmp_path):
    w = shuffle_wiring(toy, "sign", draw=1)
    w.save(tmp_path / "draw1")                       # numpy writes draw1.npz
    back = Wiring.load(tmp_path / "draw1")
    assert (back.W != w.W).nnz == 0 and np.array_equal(back.body_ids, w.body_ids)
