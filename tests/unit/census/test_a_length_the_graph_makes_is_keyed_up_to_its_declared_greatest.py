"""A length a graph makes as it runs is keyed at every class up to the greatest its container declares.

Kokoro's duration predictor sums its predicted per-phoneme durations into a frame count (`repeat_interleave` over the
rounded, clamped durations): the build made 34 frames, a run 229, and the keys of that product were missing. The
container names that length (a symbol whose source is the op's output) and declares its greatest for the request
(`constraints.max`, 50 frames a phoneme); every dim that carries it is an expression of the symbol. The derivation keys
the ops that read it at every key class from one frame to that greatest.

What this test would do if the code were wrong: a derivation at the build's length, or at the greatest alone, forms one
class - the comparison with the exhaustive enumeration fails; a length the container leaves unbounded or writes as the
build's number, read as that number, passes the refusal cells silently - they fail.

Shapes: a synthetic predictor at 23 phonemes built to 34 frames, the Kokoro geometry (640 channels, a stride-2 depthwise
transposed convolution, a 2.0 upsample); derived on a committed V100 profile's ladders."""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

import derived_census as D  # noqa: E402
from nbxtensor.tuning import autotune_bucket  # noqa: E402
from neurobrix.triton.prism import runtime_widths as RW  # noqa: E402
from neurobrix.triton import census as _census  # noqa: E402

MODEL, COMP = "synthetic-born-length", "predictor"
SEQ = (MODEL, COMP, "float32", "triton")        # the key of the sequence-graph and born-length caches
S1 = {"type": "symbol", "id": "s1", "trace": 23}
S9 = {"type": "symbol", "id": "s9", "trace": 34}                         # the frames, made by the repeat
UP = {"type": "mul", "left": S9, "right": 2, "trace": 68}
MADE = {23: S1, 34: S9, 68: UP}


def _t(shape, dtype="float32", sym=None, param=False):
    m = {"shape": list(shape), "dtype": dtype}
    if sym is not None:
        m["symbolic_shape"] = {"dims": sym, "concrete": list(shape)}
    if param:
        m["is_parameter"] = True
    return m


def _op(uid, kind, ins, outs, args, **attrs):
    return {"op_uid": uid, "op_type": kind, "input_tensor_ids": ins, "output_tensor_ids": outs,
            "attributes": {"args": args, "kwargs": {}, **attrs}}


T_ = lambda tid: {"type": "tensor", "tensor_id": tid}
S_ = lambda v: {"type": "scalar", "value": v}
L_ = lambda v: {"type": "list", "value": v}


def graph():
    """The predictor's value chain and cone, as the container builder records them: durations [1, s1, 50] ->
    sigmoid -> sum(-1) -> /1.0 -> round -> clamp(min 1) -> int64 -> squeeze -> repeat_interleave
    [34 frames, the symbol s9]; the alignment [1, s1, 34] (eq against the phoneme index); bmm with the encoding
    [1, 640, s1]; a stride-2 transposed depthwise convolution to 68; a 2.0 upsample to 68; a
    convolution over the upsampled frames."""
    t = {
        "input::dur": _t([1, 23, 50], sym=[1, S1, 50]),
        "input::enc": _t([1, 640, 23], sym=[1, 640, S1]),
        "input::idx": _t([23, 1], "int64", sym=[S1, 1]),
        "param::up.w": _t([640, 1, 3], param=True), "param::up.b": _t([640], param=True),
        "param::c.w": _t([256, 640, 3], param=True), "param::c.b": _t([256], param=True),
    }
    ops, order = {}, []

    def add(uid, kind, ins, outs_shapes, args, **attrs):
        outs = []
        for i, (shp, dt) in enumerate(outs_shapes):
            tid = f"{uid}::out_{i}"
            t[tid] = _t(shp, dt, sym=[MADE.get(d, d) for d in shp])
            outs.append(tid)
        ops[uid] = _op(uid, kind, ins, outs, args, **attrs)
        order.append(uid)
        return outs[0]
    x = add("aten.sigmoid::0", "aten::sigmoid", ["input::dur"], [([1, 23, 50], "float32")], [T_("input::dur")])
    x = add("aten.sum::0", "aten::sum", [x], [([1, 23], "float32")], [T_(x), L_([-1])], dim=[-1])
    x = add("aten.div::0", "aten::div", [x], [([1, 23], "float32")], [T_(x), S_(1.0)])
    x = add("aten.round::0", "aten::round", [x], [([1, 23], "float32")], [T_(x)])
    x = add("aten.clamp::0", "aten::clamp", [x], [([1, 23], "float32")], [T_(x), S_(1)], min=1)
    x = add("aten._to_copy::0", "aten::_to_copy", [x], [([1, 23], "int64")], [T_(x)])
    x = add("aten.squeeze::0", "aten::squeeze", [x], [([23], "int64")], [T_(x), S_(0)], dim=0)
    f = add("aten.repeat_interleave::0", "aten::repeat_interleave", [x], [([34], "int64")], [T_(x)])
    f = add("aten.unsqueeze::0", "aten::unsqueeze", [f], [([1, 34], "int64")], [T_(f), S_(0)])
    a = add("aten.eq::0", "aten::eq", ["input::idx", f], [([23, 34], "bool")], [T_("input::idx"), T_(f)])
    a = add("aten._to_copy::1", "aten::_to_copy", [a], [([23, 34], "float32")], [T_(a)])
    a = add("aten.unsqueeze::1", "aten::unsqueeze", [a], [([1, 23, 34], "float32")], [T_(a), S_(0)])
    a = add("aten.expand::0", "aten::expand", [a], [([1, 23, 34], "float32")], [T_(a), L_([1, S1, S9])])
    y = add("aten.bmm::0", "aten::bmm", ["input::enc", a], [([1, 640, 34], "float32")], [T_("input::enc"), T_(a)])
    z = add("aten.convolution::0", "aten::convolution", [y, "param::up.w", "param::up.b"],
            [([1, 640, 68], "float32")],
            [T_(y), T_("param::up.w"), T_("param::up.b"), L_([2]), L_([1]), L_([1]), S_(True), L_([1]), S_(640)],
            stride=[2], padding=[1], dilation=[1], transposed=True, output_padding=[1], groups=640)
    u = add("aten.upsample_nearest1d::0", "aten::upsample_nearest1d", [y], [([1, 640, 68], "float32")],
            [T_(y), L_([UP]), S_(2.0)])
    s = add("aten.add::0", "aten::add", [z, u], [([1, 640, 68], "float32")], [T_(z), T_(u)])
    c = add("aten.convolution::1", "aten::convolution", [s, "param::c.w", "param::c.b"],
            [([1, 256, 68], "float32")],
            [T_(s), T_("param::c.w"), T_("param::c.b"), L_([1]), L_([1]), L_([1]), S_(False), L_([0]), S_(1)],
            stride=[1], padding=[1], dilation=[1], transposed=False, output_padding=[0], groups=1)
    return {"tensors": t, "ops": ops, "execution_order": order,
            "input_tensor_ids": ["input::dur", "input::enc", "input::idx"], "output_tensor_ids": [c],
            "symbolic_context": {"symbols": {
                "s1": {"name": "seq_len", "trace_value": 23, "source": "input::dur::dim_1"},
                "s9": {"name": "frames", "trace_value": 34, "source": "aten.repeat_interleave::0::out_0::dim_0",
                       "constraints": {"min": 0, "max": {"type": "mul", "left": S1, "right": 50, "trace": 1150}}}}}}


def _Contract():
    """The plan-time contract empty, as the engine's own object says it (a stand-in class drifted: it lacked `safe`,
    which the key path reads since 2026-10-26, and the whole file stood red)."""
    from neurobrix.triton.prism.runtime_widths import conservative_contract
    return conservative_contract("the synthetic graph: no contract")


@pytest.fixture
def synthetic(monkeypatch):
    """The synthetic graph served as the component's runtime graph; the plan-time contract empty
    and every tensor at its built dtype (fp32 throughout) - what is under test is the axis."""
    _census._bind_target("c4140-4xv100-16GB-nvlink", None)     # a committed V100 profile: its ladders
    from neurobrix.triton.prism.loader import load_profile
    from tests.unit._compute_kept import set_for_test
    set_for_test(monkeypatch, hardware_profile=load_profile("c4140-4xv100-16GB-nvlink"))  # as the census binds it

    def install(g):
        D._RUNTIME_GRAPHS.pop((MODEL, COMP), None)
        for cache in (D._SEQUENCE_GRAPHS, D._BORN_LENGTHS):
            cache.pop(SEQ, None)
        D._RUNTIME_GRAPHS[(MODEL, COMP)] = g
        D._SEQUENCE_GRAPHS[SEQ] = g        # no fusible chain: the sequence launches the graph as built
        return g
    monkeypatch.setattr(D, "_contract", lambda *a, **k: _Contract())
    monkeypatch.setattr(RW, "runtime_dtypes",
                        lambda g, *a, **k: {tid: m["dtype"] for tid, m in g["tensors"].items()})
    yield install
    D._RUNTIME_GRAPHS.pop((MODEL, COMP), None)
    for cache in (D._SEQUENCE_GRAPHS, D._BORN_LENGTHS):
        cache.pop(SEQ, None)


def _derive(L, unhandled):
    return D.derive_component(MODEL, COMP, "float32", "triton", {"s1": L}, False, 0, 1, 1, unhandled)


def test_the_length_is_found_bounded_and_read(synthetic):
    synthetic(graph())
    ((one,),) = D.born_lengths(MODEL, COMP, "float32", "triton")
    assert (one.sid, one.uid) == ("s9", "aten.repeat_interleave::0")
    assert one.greatest({"s1": 94}, {"s9": 7}) == 94 * 50                 # 50 frames a phoneme, at the request's phonemes
    assert {"aten.bmm::0", "aten.convolution::0", "aten.upsample_nearest1d::0", "aten.convolution::1"} <= one.ops
    assert "aten.sigmoid::0" not in one.ops


@pytest.mark.parametrize("L", [2, 23])
def test_the_walk_meets_every_class_up_to_the_greatest(synthetic, tl_dot_gemms, L):
    """The derived keys equal the exhaustive derivation at EVERY length from one to the greatest."""
    synthetic(graph())
    u = collections.Counter()
    got = set(_derive(L, u))
    assert not D.unplaced(u), u
    want = set()
    for n in range(1, 50 * L + 1):
        want |= set(D._derive_at(MODEL, COMP, "float32", "triton", {"s1": L, "s9": n}, False, 0, 1, 1,
                                 collections.Counter()))
    assert got == want, (len(got), len(want))
    ((one,),) = D.born_lengths(MODEL, COMP, "float32", "triton")
    alone = set(D._derive_at(MODEL, COMP, "float32", "triton", {"s1": L, "s9": 50 * L}, False, 0, 1, 1,
                             collections.Counter()))
    assert len({k for k in got if k[0] in one.ops}) > len({k for k in alone if k[0] in one.ops})


def test_the_run_extents_of_kokoro_land_in_a_derived_class(synthetic, tl_dot_gemms):
    """The products two real runs made, (640, 229 frames, 94 phonemes) and (640, 150 frames, 55 phonemes), are derived
    classes: the frames on the batched product's own ladder of columns, the phonemes on its ladder of depths."""
    synthetic(graph())
    AB = autotune_bucket()
    for phonemes, frames in ((94, 229), (55, 150)):
        want = (640, AB.bucket_of(AB.BATCHED_COLUMNS, frames), AB.bucket_of(AB.BATCHED_DEPTH, phonemes))
        assert want in {k[:3] for uid, _q, k in _derive(phonemes, collections.Counter()) if uid == "aten.bmm::0"}


def test_the_matrix_unit_places_the_gemms_keyless_and_the_derivation_says_so(synthetic):
    """The V100 profile as committed (its m8n8k4 unit, fp32 split): the fp32 bmm runs on the unit with no
    autotune key. The derivation forms none for it and records it as PLACED (`KEYLESS aten::bmm`), never as
    unhandled: a model of such ops alone is proven keyless, not refused. The fp32 convolution keeps its key
    (its window has no measured `fp32_split.conv` row: `launch_keys.matrix_unit_conv_operands`)."""
    synthetic(graph())
    u = collections.Counter()
    got = {uid for uid, _q, _k in _derive(94, u)}
    assert "aten.bmm::0" not in got and "aten.convolution::1" in got, got
    assert u[f"{D.KEYLESS}aten::bmm"] > 0, u
    assert not D.unplaced(u), u


def test_a_length_with_no_greatest_is_refused_by_name(synthetic):
    g = graph()
    g["symbolic_context"]["symbols"]["s9"]["constraints"]["max"] = None
    synthetic(g)
    u = collections.Counter()
    assert _derive(94, u) == []
    assert any("the length s9 that aten.repeat_interleave::0 makes has no greatest one" in w for w in D.unplaced(u)), u


def test_a_length_the_request_bounds_is_keyed_up_to_that_bound(synthetic, tl_dot_gemms):
    """Kokoro's container leaves its frames unbounded: the greatest is the request's, as the plan's
    (`FlowBindings.born_lengths`), and the keys are those of a container that declares it."""
    declared, u = graph(), collections.Counter()
    declared["symbolic_context"]["symbols"]["s9"]["constraints"]["max"] = 200
    synthetic(declared)
    want = _derive(23, u)
    unbounded = graph()
    unbounded["symbolic_context"]["symbols"]["s9"]["constraints"]["max"] = None
    synthetic(unbounded)
    got = D.derive_component(MODEL, COMP, "float32", "triton", {"s1": 23}, False, 0, 1, 1, u, bounded={"s9": 200})
    assert got == want and got and not D.unplaced(u), u
    length = D.BornLength("s9", "op", None, ())
    assert length.greatest({}, {"s9": 201}) == 201, "the bound itself is a length the request can give"
    with pytest.raises(D.LengthNotDeclared):
        length.greatest({}, {})


def _written_as_the_build_s_number():
    """The graph of a container that writes the frames as 34 and names no symbol for them."""
    g = graph()
    del g["symbolic_context"]["symbols"]["s9"]
    for meta in g["tensors"].values():
        if "symbolic_shape" in meta:
            meta["symbolic_shape"]["dims"] = [d["trace"] if d in (S9, UP) else d for d in meta["symbolic_shape"]["dims"]]
    return g


def test_a_length_written_as_the_build_s_number_is_refused_by_name(synthetic):
    synthetic(_written_as_the_build_s_number())
    u = collections.Counter()
    assert _derive(94, u) == []
    assert any("aten.repeat_interleave::0 (aten::repeat_interleave) makes a length" in w for w in D.unplaced(u)), u


@pytest.mark.parametrize("told", ["output_size", "a symbol output_size", "an int repeat", "stored durations", "no kernel after it",
                                  "no kernel reads it"])
def test_an_extent_no_value_decides_is_not_one(synthetic, told):
    g = _written_as_the_build_s_number()
    repeat = g["ops"]["aten.repeat_interleave::0"]
    if told == "output_size":
        repeat["attributes"]["kwargs"]["output_size"] = S_(34)
    elif told == "a symbol output_size":
        repeat["attributes"]["kwargs"]["output_size"] = S1
    elif told == "an int repeat":
        repeat["attributes"]["args"] += [S_(2)]
    elif told == "stored durations":
        g["tensors"]["input::dur"]["is_parameter"] = True
        for meta in g["tensors"].values():
            meta.pop("symbolic_shape", None)
    else:
        cut = g["execution_order"].index("aten.unsqueeze::0") + (told == "no kernel reads it")
        for uid in g["execution_order"][cut:]:
            g["ops"].pop(uid)
        g["execution_order"], g["output_tensor_ids"] = g["execution_order"][:cut], []
        if told == "no kernel reads it":                       # a kernel runs after it, on the encoding alone
            g["tensors"]["other"] = _t([1, 640, 640])
            g["ops"]["aten.bmm::9"] = _op("aten.bmm::9", "aten::bmm", ["input::enc", "input::enc"], ["other"],
                                          [T_("input::enc"), T_("input::enc")])
            g["execution_order"].append("aten.bmm::9")
    synthetic(g)
    assert D.born_lengths(MODEL, COMP, "float32", "triton") == []


def test_an_argument_of_another_value_sized_op_tells_no_size():
    """`unique(x, sorted)`: its one number is no repeat, and its length is made of values like any other."""
    g = _written_as_the_build_s_number()
    g["ops"]["aten.repeat_interleave::0"].update(op_type="aten::unique")
    g["ops"]["aten.repeat_interleave::0"]["attributes"]["args"] += [S_(True)]
    assert D._unnamed_length(g, "aten.repeat_interleave::0", set())


def test_lengths_an_op_reads_together_are_walked_together_and_the_others_apart(synthetic):
    """Three lengths, the last two read by one op: two groups, the pair whole."""
    t = {"input::d": _t([1, 4], "int64", sym=[1, S1])}
    ops, symbols = {}, {"s1": {"name": "seq_len", "trace_value": 4, "source": "input::d::dim_1"}}
    for i in range(3):
        sid, uid, out = f"s{i + 2}", f"aten.repeat_interleave::{i}", f"aten.repeat_interleave::{i}::out_0"
        dim = {"type": "symbol", "id": sid, "trace": 9}
        t[out] = _t([9], "int64", sym=[dim])
        ops[uid] = _op(uid, "aten::repeat_interleave", ["input::d"], [out], [T_("input::d")])
        symbols[sid] = {"name": "n", "trace_value": 9, "source": f"{uid}::out_0::dim_0", "constraints": {"min": 0, "max": 9}}
    read = ["aten.repeat_interleave::1::out_0", "aten.repeat_interleave::2::out_0"]
    t["both"] = _t([9], "int64")
    ops["aten.add::0"] = _op("aten.add::0", "aten::add", read, ["both"], [T_(x) for x in read])
    synthetic({"tensors": t, "ops": ops, "execution_order": list(ops), "input_tensor_ids": ["input::d"],
               "output_tensor_ids": ["both"], "symbolic_context": {"symbols": symbols}})
    groups = D.born_lengths(MODEL, COMP, "float32", "triton")
    assert [sorted(one.sid for one in group) for group in groups] == [["s2"], ["s3", "s4"]]


def test_what_a_run_hands_on_at_a_length_it_makes_is_named(synthetic, monkeypatch):
    """A stage fed from an output that carries the length reads the greatest shape, and is told so (`Outputs.made`)."""
    g = synthetic(graph())
    g["output_tensor_ids"].append("aten.sigmoid::0::out_0")         # an output of the request's own length beside it
    monkeypatch.setitem(D._RAW_GRAPHS, (MODEL, COMP), g)
    _launches, outs = D.run_at_inputs(MODEL, COMP, "float32", "triton", {"dur": [1, 2, 50], "enc": [1, 640, 2], "idx": [2, 1]},
                                      False, (0, 1, 1), collections.Counter())
    assert outs["output_0"] == [1, 256, 2 * 50 * 2] and outs["output_1"] == [1, 2, 50]
    assert outs.made == {"output_0"}


@pytest.mark.parametrize("low", [2, 7])
def test_a_length_the_algebra_does_not_admit_launches_nothing(low):
    """Below `low` the graph's own algebra goes negative: the walk finds where it starts, and refuses a whole range."""
    def derive(at):
        if at["s9"] < low:
            raise D.NegativeExtent("too short")
        return {("op", "kernel", (at["s9"] // 4,))}
    assert D.walked_lengths({"s9": 20}, derive, "m/c") == {("op", "kernel", (n // 4,)) for n in range(low, 21)}
    with pytest.raises(D.NegativeExtent):
        D.walked_lengths({"s9": low - 1}, derive, "m/c")


def test_two_lengths_are_walked_in_every_pair(capsys):
    met = D.walked_lengths({"a": 3, "b": 2}, lambda at: {("op", "kernel", (at["a"], at["b"]))}, "m/c")
    assert met == {("op", "kernel", (a, b)) for a in (1, 2, 3) for b in (1, 2)}
    assert capsys.readouterr().out.count("[derived] length m/c a 1..3") == 1       # one line, not one a value of `a`


def test_the_side_of_an_inner_length_is_read_at_the_outer_one_being_walked():
    """`b` falls on a split step at one value of `a` only, which is not the greatest: its walk reads the side at that `a`."""
    def side(at):
        return at["a"] == 1 and at["b"] % 16 == 0
    keys = D.walked_lengths({"a": 2, "b": 26}, lambda at: {("op", "kernel", (at["a"], side(at)))}, "m/c", sides=side)
    assert keys == {("op", "kernel", one) for one in ((1, False), (1, True), (2, False))}


def _reader(*lengths):
    """The graph of a component that only writes these lengths."""
    return {"tensors": {"input::x": _t([d["trace"] for d in lengths], sym=list(lengths))}, "ops": {}, "execution_order": []}


def test_a_length_handed_to_another_component_is_walked_in_what_it_reads(synthetic):
    """The predictor hands its frames over twice as many (`UP`), at a phoneme count (`s1`) the request states: each
    reader's axis follows the producer's expression at every length, its other symbols stay as bound."""
    g = synthetic(graph())
    fed = {"s4": ("predictor", UP), "s5": ("predictor", {"type": "add", "left": S9, "right": S1, "trace": 57})}
    seen = []

    def derive(symbols):
        seen.append(dict(symbols))
        return {("op", "conv1d", (symbols["s4"],))}
    keys = D.walked_fed_lengths(fed, {"predictor": {"s1": 3, "s9": 5}}, {"predictor": g}.__getitem__,
                                {"s0": 1, "s4": 99, "s5": 99}, derive, "reader", _reader())
    assert keys == {("op", "conv1d", (2 * n,)) for n in range(1, 6)}
    assert sorted(seen, key=lambda one: one["s4"]) == [{"s0": 1, "s4": 2 * n, "s5": n + 3} for n in range(1, 6)]


def test_a_length_handed_over_is_walked_on_both_sides_of_a_split_step(synthetic):
    """One key at both ends and another at the multiples of 16 between them: the reader's own lengths say so."""
    g = synthetic(graph())

    def key(n):
        return ("op", "conv1d", n % 16 == 0)
    keys = D.walked_fed_lengths({"s4": ("predictor", UP)}, {"predictor": {"s9": 13}}, {"predictor": g}.__getitem__,
                                {"s4": 99}, lambda symbols: {key(symbols["s4"])}, "reader",
                                _reader({"type": "symbol", "id": "s4", "trace": 68}))
    assert keys == {key(2 * n) for n in range(1, 14)} and key(2) == key(26) != key(16)


def test_a_length_is_followed_from_the_component_that_makes_it_and_no_other(synthetic):
    """Two producers name their length alike, and one of them makes a second one nothing reads."""
    g = synthetic(graph())
    two = {**g, "symbolic_context": {"symbols": {**g["symbolic_context"]["symbols"], "s8": {
        "name": "n", "trace_value": 2, "source": "aten.eq::0::out_0::dim_0", "constraints": {"min": 0, "max": 2}}}}}
    seen = []

    def derive(symbols):
        seen.append((symbols["s4"], symbols["s5"]))
        return {("op", "kernel", seen[-1])}                  # every length its own class: none is skipped
    D.walked_fed_lengths({"s4": ("first", S9), "s5": ("second", S9)}, {"first": {"s9": 2, "s8": 7}, "second": {"s9": 3}},
                         {"first": two, "second": g}.__getitem__, {"s4": 9, "s5": 9}, derive, "reader", _reader())
    assert sorted(seen) == [(a, b) for a in (1, 2) for b in (1, 2, 3)]
