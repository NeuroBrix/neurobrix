"""Precision calibration - the DtypeEngine fp32-island detector.

A per-artifact record of the largest magnitude every op produced on the
conservative reference path (a whole request, every pass); the engine derives
its fp32 islands from it for the compute dtype at hand. No model name, no
module name, no hand-written list anywhere. Lever record:
validation_outputs/precision_census_2026_09_05/RECORD.md.
"""
import json
import math

import pytest
import torch

from neurobrix.core.dtype import calibration as cal


def _dag():
    """x --mm::0--> big --view::0--> v --mm::1--> y --add::0--> z ; small --exp::0--> e
    mm::0's output is over range; view::0 aliases it; mm::1 READS it; add::0
    reads mm::1's (in-range) output; exp::0 is far from all of it."""
    ops = {
        "aten.mm::0": {"op_type": "aten::mm", "parent_module": "block.0.ffn.down",
                       "input_tensor_ids": ["input::x", "param::w0"], "output_tensor_ids": ["aten.mm::0::out_0"]},
        "aten.view::0": {"op_type": "aten::view", "parent_module": "block.0.ffn.down",
                         "input_tensor_ids": ["aten.mm::0::out_0"], "output_tensor_ids": ["aten.view::0::out_0"]},
        "aten.mm::1": {"op_type": "aten::mm", "parent_module": "block.1.attn.q",
                       "input_tensor_ids": ["aten.view::0::out_0", "param::w1"], "output_tensor_ids": ["aten.mm::1::out_0"]},
        "aten.add::0": {"op_type": "aten::add", "parent_module": "block.1",
                        "input_tensor_ids": ["aten.mm::1::out_0", "input::x"], "output_tensor_ids": ["aten.add::0::out_0"]},
        "aten.exp::0": {"op_type": "aten::exp", "parent_module": "block.1",
                        "input_tensor_ids": ["input::x"], "output_tensor_ids": ["aten.exp::0::out_0"]},
        "aten.add_::0": {"op_type": "aten::add_", "parent_module": "block.1",
                         "input_tensor_ids": ["aten.view::0::out_0"], "output_tensor_ids": ["aten.add_::0::out_0"]},
    }
    return {"component_name": "t", "ops": ops, "execution_order": list(ops),
            "tensors": {}, "input_tensor_ids": ["input::x"], "output_tensor_ids": ["aten.add::0::out_0"]}


def test_bound_is_the_dtype_max_over_the_headroom():
    assert cal.island_bound(torch.float16, headroom_bits=2) == pytest.approx(65504.0 / 4)
    assert cal.island_bound(torch.float16, headroom_bits=0) == pytest.approx(65504.0)
    assert cal.island_bound(torch.bfloat16, headroom_bits=2) > 1e37
    assert cal.island_bound(torch.float32, headroom_bits=2) > 1e37


def test_islands_pin_the_producer_and_every_reader_of_an_over_range_value():
    max_abs = {"aten.mm::0": 1.4e5, "aten.view::0": 1.4e5, "aten.mm::1": 12.0,
               "aten.add::0": 13.0, "aten.exp::0": 3.0, "aten.add_::0": 1.4e5}
    pinned = cal.islands_from_calibration(_dag(), max_abs, bound=16376.0)
    # the producer, and the compute op that READS the over-range value
    assert "aten.mm::0" in pinned and "aten.mm::1" in pinned
    # a view carries no kernel: never pinned; an in-place op neither
    assert "aten.view::0" not in pinned and "aten.add_::0" not in pinned
    # in-range ops downstream and elsewhere are untouched
    assert "aten.add::0" not in pinned and "aten.exp::0" not in pinned


def test_islands_are_empty_when_nothing_exceeds_and_on_wide_dtypes():
    max_abs = {u: 100.0 for u in _dag()["ops"]}
    assert cal.islands_from_calibration(_dag(), max_abs, bound=16376.0) == frozenset()
    max_abs["aten.mm::0"] = 1.4e5
    assert cal.islands_from_calibration(_dag(), max_abs, bound=cal.island_bound(torch.bfloat16, 2)) == frozenset()


def test_a_non_finite_reference_value_is_no_island():
    """±inf and NaN are representable in fp16 (a -inf mask fill, log(0) in a
    position bucket): they never pin, and a record that stored inf for an op
    (finite / non-finite not yet told apart) never pins either."""
    max_abs = {u: 1.0 for u in _dag()["ops"]}
    max_abs["aten.exp::0"] = math.inf
    assert "aten.exp::0" not in cal.islands_from_calibration(_dag(), max_abs, bound=16376.0)
    max_abs["aten.mm::0"] = math.nan
    assert cal.islands_from_calibration(_dag(), max_abs, bound=16376.0) == frozenset()

def test_an_unrecorded_op_is_pinned_conservative_fp32():
    pinned = cal.islands_from_calibration(_dag(), {"aten.mm::1": 2e5}, bound=16376.0)
    assert pinned == frozenset({"aten.mm::0", "aten.exp::0", "aten.mm::1", "aten.add::0"})
    assert "aten.view::0" not in pinned and "aten.add_::0" not in pinned


def test_graph_signature_changes_with_the_build_not_with_the_values():
    d = _dag()
    s1 = cal.graph_signature(d)
    d2 = _dag(); d2["ops"]["aten.mm::1"]["op_type"] = "aten::addmm"
    assert s1 != cal.graph_signature(d2)
    assert s1 == cal.graph_signature(_dag())


def test_record_round_trip_keeps_non_finite_values(tmp_path):
    rec = cal.CalibrationRecord.build(
        model_name="m", component="t", dag=_dag(),
        max_abs={"aten.mm::0": 1.4e5, "aten.exp::0": math.inf},
        stimulus={"prompt": "p", "steps": 2}, passes=3, reference="conservative",
        non_finite=["aten.exp::0"])
    path = tmp_path / "t.json"
    rec.save(path)
    back = cal.CalibrationRecord.load(path)
    assert back.max_abs["aten.mm::0"] == 1.4e5 and math.isinf(back.max_abs["aten.exp::0"])
    assert back.non_finite == ["aten.exp::0"]
    assert back.graph_signature == cal.graph_signature(_dag())
    assert back.matches(_dag())
    other = _dag(); other["ops"]["aten.mm::1"]["op_type"] = "aten::addmm"
    assert not back.matches(other)
    assert json.loads(path.read_text())["format"] == cal.FORMAT


def test_store_paths_are_per_model_branch_and_component(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "STORE_ROOT", tmp_path)
    from neurobrix import branch_door
    for branch in ("pytorch", "triton"):
        assert cal.store_path("Sana_1600M", "transformer", branch) == tmp_path / branch / "calibration" / "Sana_1600M" / "transformer.json"
    assert cal.store_path("Sana_1600M", "transformer") == tmp_path / branch_door.side() / "calibration" / "Sana_1600M" / "transformer.json"
    assert cal.load_record("Sana_1600M", "transformer") is None
    rec = cal.CalibrationRecord.build("Sana_1600M", "transformer", _dag(), {"aten.mm::0": 1.0},
                                      stimulus={}, passes=1, reference="conservative")
    rec.save(cal.store_path("Sana_1600M", "transformer"))
    assert cal.load_record("Sana_1600M", "transformer").max_abs == {"aten.mm::0": 1.0}


def test_census_accumulates_the_max_over_passes_without_host_sync():
    census = cal.RangeCensus()
    census.observe("a", torch.tensor([1.0, -3.0]))
    census.observe("a", torch.tensor([2.0, 0.5]))
    census.observe("b", (torch.tensor([7.0]), torch.tensor([9], dtype=torch.int64)))  # tuple output, ints ignored
    census.observe("c", torch.tensor([5], dtype=torch.int64))                        # integer-only: not recorded
    census.observe("d", torch.tensor([float("inf"), -2.0, float("nan")]))           # finite max 2, non-finite seen
    census.observe("e", torch.tensor([], dtype=torch.float32))                       # empty: not recorded
    out = census.finalize()
    assert out["a"] == 3.0 and out["b"] == 7.0 and out["d"] == 2.0
    assert "c" not in out and "e" not in out
    assert census.non_finite_ops() == ["d"]
    assert census.passes == 0  # passes are counted by the sequence, at run boundaries
    census.pass_done(); census.pass_done()
    assert census.passes == 2


def test_bind_freezes_the_signature_before_the_executor_rewrites_its_graph():
    """The executor rewrites its graph after the contract is resolved; the
    record must carry the identity seen at resolve time or every later
    load would report a stale record and stay conservative (2026-09-05)."""
    dag = _dag()
    census = cal.RangeCensus()
    census.bind(dag)
    frozen = census.signature
    dag["ops"]["aten.mm::1"]["op_type"] = "aten::clone"      # a later in-place rewrite
    rec = cal.CalibrationRecord.build("m", "t", dag, {"aten.mm::0": 1.0}, stimulus={},
                                      passes=1, reference="conservative",
                                      graph_signature=census.signature)
    assert rec.graph_signature == frozen and rec.matches(_dag()) and not rec.matches(dag)


def test_non_floating_unobserved_ops_are_not_pinned_conservative_fp32():
    dag = {
        "execution_order": ["aten.tril::0", "aten.add::0", "aten.mm::0", "aten.mul::0", "aten.fft::0"],
        "tensors": {
            "m": {"dtype": "bool"},
            "y": {"dtype": "float32"},
            "no_dtype": {"shape": [2]},
            "c": {"dtype": "complex64"},
        },
        "ops": {
            "aten.tril::0": {"op_type": "aten::tril", "input_tensor_ids": [], "output_tensor_ids": ["m"]},
            "aten.add::0": {"op_type": "aten::add", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"]},
            "aten.mm::0": {"op_type": "aten::mm", "input_tensor_ids": ["y"], "output_tensor_ids": ["z"]},
            "aten.mul::0": {"op_type": "aten::mul", "input_tensor_ids": ["y"], "output_tensor_ids": ["no_dtype"]},
            "aten.fft::0": {"op_type": "aten::fft_rfft", "input_tensor_ids": ["y"], "output_tensor_ids": ["c"]},
        },
    }
    pinned = cal.islands_from_calibration(dag, {"aten.add::0": 1.0}, bound=16376.0)
    assert "aten.tril::0" not in pinned
    assert "aten.add::0" not in pinned
    assert "aten.mm::0" in pinned
    assert "aten.mul::0" in pinned
    assert "aten.fft::0" in pinned


def test_pinnable_includes_sdpa_and_pins_attention_reading_over_range_q():
    """An attention op reading an over-range fp32 Q (via view/transpose metadata chain)
    must be pinned to fp32 by islands_from_calibration so narrowest alignment on fp16-only
    hardware (Volta) never downcasts Q (> 65504) to fp16 (+Inf -> NaN)."""
    from neurobrix.core.dtype.calibration import island_bound, islands_from_calibration, pinnable

    for op_name in (
        "aten::_scaled_dot_product_efficient_attention",
        "aten::_scaled_dot_product_flash_attention",
        "aten::_scaled_dot_product_attention",
        "aten::scaled_dot_product_attention",
        "aten::multi_head_attention_forward",
    ):
        assert pinnable(op_name) is True, op_name

    dag = {
        "execution_order": ["aten.addmm::60", "aten.view::382", "aten.transpose::132", "aten._scaled_dot_product_efficient_attention::14"],
        "ops": {
            "aten.addmm::60": {
                "op_type": "aten::addmm",
                "input_tensor_ids": ["b", "x", "w"],
                "output_tensor_ids": ["q_lin"],
            },
            "aten.view::382": {
                "op_type": "aten::view",
                "input_tensor_ids": ["q_lin"],
                "output_tensor_ids": ["q_view"],
            },
            "aten.transpose::132": {
                "op_type": "aten::transpose",
                "input_tensor_ids": ["q_view"],
                "output_tensor_ids": ["q_t"],
            },
            "aten._scaled_dot_product_efficient_attention::14": {
                "op_type": "aten::_scaled_dot_product_efficient_attention",
                "input_tensor_ids": ["q_t", "k_fp16", "v_fp16"],
                "output_tensor_ids": ["sdpa_out", "lse", "seed", "offset"],
            },
        },
        "tensors": {
            "q_lin": {"dtype": "float32"},
            "q_view": {"dtype": "float32"},
            "q_t": {"dtype": "float32"},
            "k_fp16": {"dtype": "float16"},
            "v_fp16": {"dtype": "float16"},
            "sdpa_out": {"dtype": "float32"},
        },
    }
    max_abs = {
        "aten.addmm::60": 122839.0,
        "aten.view::382": 122839.0,
        "aten.transpose::132": 122839.0,
        "aten._scaled_dot_product_efficient_attention::14": 0.38,
    }
    pins = islands_from_calibration(dag, max_abs, island_bound("float16", 2))
    assert "aten.addmm::60" in pins
    assert "aten._scaled_dot_product_efficient_attention::14" in pins


def test_pinned_sdpa_runs_in_fp32_without_nan_when_q_exceeds_fp16_max():
    """When an SDPA op is pinned in fp32_op_uids, DtypeEngine upcasts K/V to fp32 so
    over-range Q (1e5 > 65504) produces finite fp32 output instead of fp16 +Inf -> NaN."""
    import torch
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine

    q = torch.full((1, 2, 4, 8), 100000.0, dtype=torch.float32)
    k = torch.ones((1, 2, 4, 8), dtype=torch.float16)
    v = torch.ones((1, 2, 4, 8), dtype=torch.float16)

    eng = DtypeEngine(
        torch.float16,
        graph_dtype=torch.bfloat16,
        activations_fp16_safe=True,
        fp32_op_uids=frozenset({"aten._scaled_dot_product_efficient_attention::14"}),
    )
    def fake_sdpa(qq, kk, vv):
        assert qq.dtype == torch.float32 and kk.dtype == torch.float32 and vv.dtype == torch.float32
        return torch.nn.functional.scaled_dot_product_attention(qq, kk, vv)

    wrapped = eng.compile_op(
        "aten::_scaled_dot_product_efficient_attention",
        fake_sdpa,
        {},
        op_uid="aten._scaled_dot_product_efficient_attention::14",
    )
    out = wrapped(q, k, v)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# Signed graph degrees and degree-scaled FP32 island bounds
# ---------------------------------------------------------------------------


def _op(op_type, ins, outs, attrs=None):
    d = {"op_type": op_type, "input_tensor_ids": list(ins), "output_tensor_ids": list(outs)}
    if attrs is not None:
        d["attributes"] = attrs
    return d


def _make_dag(ops, tensors=None):
    return {
        "execution_order": list(ops),
        "ops": ops,
        "tensors": tensors or {},
    }


def test_newgelu_pow3_bound_1023_5_and_output_stays_16376():
    """(a) NewGELU: pow(x, 3) has degree 3 (bound 1023.5), while 0.5 * x * (1 + tanh(...))
    stays degree 1 (bound 16376.0) because tanh is bounded (degree 0)."""
    dag = _make_dag({
        "aten.pow::0": _op("aten::pow", ["input::x"], ["p3"], {"exponent": 3.0}),
        "aten.mul::0": _op("aten::mul", ["p3"], ["c_p3"], {"args": [{"type": "tensor", "tensor_id": "p3"}, {"type": "scalar", "value": 0.044715}]}),
        "aten.add::0": _op("aten::add", ["input::x", "c_p3"], ["inner"]),
        "aten.tanh::0": _op("aten::tanh", ["inner"], ["th"]),
        "aten.add::1": _op("aten::add", ["th"], ["one_plus_th"]),
        "aten.mul::1": _op("aten::mul", ["input::x"], ["half_x"], {"args": [{"type": "tensor", "tensor_id": "input::x"}, {"type": "scalar", "value": 0.5}]}),
        "aten.mul::2": _op("aten::mul", ["half_x", "one_plus_th"], ["gelu_out"]),
    })
    degs = cal.op_degrees(dag)
    assert degs["aten.pow::0"] == pytest.approx(3.0)
    assert degs["aten.tanh::0"] == pytest.approx(0.0)
    assert degs["aten.add::1"] == pytest.approx(0.0)
    assert degs["aten.mul::1"] == pytest.approx(1.0)
    assert degs["aten.mul::2"] == pytest.approx(1.0)

    bound = cal.island_bound("float16", 2)  # 16376.0
    # Just below 1023.5 -> not pinned; just above 1023.5 -> pinned
    base_obs = {u: 1.0 for u in dag["ops"]}
    base_obs["aten.pow::0"] = 1023.0
    base_obs["aten.mul::2"] = 16000.0
    assert "aten.pow::0" not in cal.islands_from_calibration(dag, base_obs, bound)
    assert "aten.mul::2" not in cal.islands_from_calibration(dag, base_obs, bound)

    over_pow = dict(base_obs, **{"aten.pow::0": 1024.0})
    pins = cal.islands_from_calibration(dag, over_pow, bound)
    assert "aten.pow::0" in pins
    assert "aten.mul::0" in pins  # immediate reader of over-range pow output
    assert "aten.mul::2" not in pins

    over_out = dict(base_obs, **{"aten.mul::2": 16377.0})
    assert "aten.mul::2" in cal.islands_from_calibration(dag, over_out, bound)


def test_silu_stays_degree_1_and_bound_16376():
    """(b) Decomposed SiLU (x * sigmoid(x)) and fused silu(x) both stay degree 1 (bound 16376)."""
    dag = _make_dag({
        "aten.sigmoid::0": _op("aten::sigmoid", ["input::x"], ["s"]),
        "aten.mul::0": _op("aten::mul", ["input::x", "s"], ["silu_decomp"]),
        "aten.silu::0": _op("aten::silu", ["input::x"], ["silu_fused"]),
    })
    degs = cal.op_degrees(dag)
    assert degs["aten.sigmoid::0"] == pytest.approx(0.0)
    assert degs["aten.mul::0"] == pytest.approx(1.0)
    assert degs["aten.silu::0"] == pytest.approx(1.0)

    bound = cal.island_bound("float16", 2)
    assert cal.islands_from_calibration(
        dag, {"aten.sigmoid::0": 1.0, "aten.mul::0": 16375.0, "aten.silu::0": 16375.0}, bound
    ) == frozenset()
    pins = cal.islands_from_calibration(
        dag, {"aten.sigmoid::0": 1.0, "aten.mul::0": 16377.0, "aten.silu::0": 16377.0}, bound
    )
    assert "aten.mul::0" in pins and "aten.silu::0" in pins


def test_geglu_and_projection_bound_4094():
    """(c) GeGLU product and its down projection have degree 2 (bound 4094.0):
    pinned at 4864.5 and 9649.1, free at 456.7."""
    dag = _make_dag({
        "aten.t::0": _op("aten::t", ["param::wi_0.weight"], ["w0_t"]),
        "aten.t::1": _op("aten::t", ["param::wi_1.weight"], ["w1_t"]),
        "aten.t::2": _op("aten::t", ["param::wo.weight"], ["wo_t"]),
        "aten.mm::0": _op("aten::mm", ["input::x", "w0_t"], ["h0"]),
        "aten.mm::1": _op("aten::mm", ["input::x", "w1_t"], ["h1"]),
        "aten.gelu::0": _op("aten::gelu", ["h0"], ["g0"]),
        "aten.mul::0": _op("aten::mul", ["g0", "h1"], ["gated"]),
        "aten.mm::2": _op("aten::mm", ["gated", "wo_t"], ["down"]),
        "aten.view::0": _op("aten::view", ["down"], ["down_v"]),
        "aten.add::0": _op("aten::add", ["input::x", "down_v"], ["res"]),
    })
    degs = cal.op_degrees(dag)
    assert degs["aten.mm::0"] == pytest.approx(1.0)
    assert degs["aten.mm::1"] == pytest.approx(1.0)
    assert degs["aten.mul::0"] == pytest.approx(2.0)
    assert degs["aten.mm::2"] == pytest.approx(2.0)

    bound = cal.island_bound("float16", 2)  # 16376.0 -> deg 2 bound = 4094.0
    obs_free = {u: 1.0 for u in dag["ops"]}
    obs_free["aten.mm::2"] = 456.7
    assert "aten.mm::2" not in cal.islands_from_calibration(dag, obs_free, bound)

    for val in (4864.5, 9649.1):
        obs_over = dict(obs_free, **{"aten.mm::2": val})
        pins = cal.islands_from_calibration(dag, obs_over, bound)
        assert "aten.mm::2" in pins
        assert "aten.add::0" in pins  # over propagates through view to reader
        assert "aten.view::0" not in pins


def test_rms_norm_fused_and_decomposed_reset_downstream_to_degree_1():
    """(d) Fused rms_norm and decomposed variants (rsqrt, pow -0.5, div by sqrt)
    all cancel back to degree 1 so the next block stays at bound 16376."""
    # 1. Fused custom::rms_norm on a degree-2 input
    dag_fused = _make_dag({
        "aten.mul::0": _op("aten::mul", ["input::a", "input::b"], ["d2"]),
        "custom.rms_norm::0": _op("custom::rms_norm", ["d2", "param::norm.w"], ["n_out"]),
        "aten.mm::0": _op("aten::mm", ["n_out", "param::w"], ["next_mm"]),
    })
    assert cal.op_degrees(dag_fused)["custom.rms_norm::0"] == pytest.approx(1.0)
    assert cal.op_degrees(dag_fused)["aten.mm::0"] == pytest.approx(1.0)

    # 2. Decomposed with rsqrt: x * rsqrt(mean(pow(x, 2)) + eps) on degree-4 input
    dag_rsqrt = _make_dag({
        "aten.pow::in": _op("aten::pow", ["input::x"], ["x4"], {"exponent": 4.0}),
        "aten.pow::sq": _op("aten::pow", ["x4"], ["x_sq"], {"exponent": 2.0}),
        "aten.mean::0": _op("aten::mean", ["x_sq"], ["m"]),
        "aten.add::0": _op("aten::add", ["m"], ["m_eps"]),
        "aten.rsqrt::0": _op("aten::rsqrt", ["m_eps"], ["inv_rms"]),
        "aten.mul::norm": _op("aten::mul", ["x4", "inv_rms"], ["n_out"]),
        "aten.mm::next": _op("aten::mm", ["n_out", "param::w"], ["next_mm"]),
    })
    degs_r = cal.op_degrees(dag_rsqrt)
    assert degs_r["aten.pow::sq"] == pytest.approx(4.0)  # returned degree capped at 4.0
    assert degs_r["aten.mul::norm"] == pytest.approx(1.0)  # 4 + (-4) -> max(1, 0) = 1.0
    assert degs_r["aten.mm::next"] == pytest.approx(1.0)

    # 3. Decomposed with pow(-0.5)
    dag_pow_neg = _make_dag({
        "aten.mul::in": _op("aten::mul", ["input::a", "input::b"], ["x2"]),
        "aten.square::0": _op("aten::square", ["x2"], ["x_sq"]),
        "aten.mean::0": _op("aten::mean", ["x_sq"], ["m"]),
        "aten.pow::neg": _op("aten::pow", ["m"], ["inv_rms"], {"exponent": -0.5}),
        "aten.mul::norm": _op("aten::mul", ["x2", "inv_rms"], ["n_out"]),
        "aten.mm::next": _op("aten::mm", ["n_out", "param::w"], ["next_mm"]),
    })
    degs_p = cal.op_degrees(dag_pow_neg)
    assert degs_p["aten.pow::neg"] == pytest.approx(-2.0)
    assert degs_p["aten.mul::norm"] == pytest.approx(1.0)
    assert degs_p["aten.mm::next"] == pytest.approx(1.0)

    # 4. Decomposed with div by sqrt: x / sqrt(mean(x**2) + eps)
    dag_div = _make_dag({
        "aten.mul::in": _op("aten::mul", ["input::a", "input::b"], ["x2"]),
        "aten.pow::sq": _op("aten::pow", ["x2"], ["x_sq"], {"exponent": 2.0}),
        "aten.mean::0": _op("aten::mean", ["x_sq"], ["m"]),
        "aten.sqrt::0": _op("aten::sqrt", ["m"], ["rms"]),
        "aten.div::norm": _op("aten::div", ["x2", "rms"], ["n_out"]),
        "aten.mm::next": _op("aten::mm", ["n_out", "param::w"], ["next_mm"]),
    })
    degs_d = cal.op_degrees(dag_div)
    assert degs_d["aten.sqrt::0"] == pytest.approx(2.0)
    assert degs_d["aten.div::norm"] == pytest.approx(1.0)
    assert degs_d["aten.mm::next"] == pytest.approx(1.0)

    # 5. Decomposed with reciprocal(sqrt(...))
    dag_recip = _make_dag({
        "aten.pow::sq": _op("aten::pow", ["input::x"], ["x_sq"], {"exponent": 2.0}),
        "aten.sqrt::0": _op("aten::sqrt", ["x_sq"], ["rms"]),
        "aten.reciprocal::0": _op("aten::reciprocal", ["rms"], ["inv_rms"]),
        "aten.mul::norm": _op("aten::mul", ["input::x", "inv_rms"], ["n_out"]),
    })
    assert cal.op_degrees(dag_recip)["aten.reciprocal::0"] == pytest.approx(-1.0)
    assert cal.op_degrees(dag_recip)["aten.mul::norm"] == pytest.approx(1.0)

    # Downstream mm at 10000 (< 16376) is NOT pinned in any of the decomposed norms
    bound = cal.island_bound("float16", 2)
    for d in (dag_fused, dag_rsqrt, dag_pow_neg, dag_div):
        obs = {u: 1.0 for u in d["ops"]}
        next_uid = "aten.mm::0" if "aten.mm::0" in obs else "aten.mm::next"
        obs[next_uid] = 10000.0
        assert next_uid not in cal.islands_from_calibration(d, obs, bound)


def test_bf16_fp32_and_headroom_zero_are_unchanged():
    """(e) bf16, fp32 and float16 with headroom_bits=0 have margin=1.0 (no degree tightening)."""
    dag = _make_dag({
        "aten.pow::0": _op("aten::pow", ["input::x"], ["p3"], {"exponent": 3.0}),
    })
    for bound in (
        cal.island_bound("bfloat16", 2),
        cal.island_bound("float32", 2),
        cal.island_bound("float16", 0),
    ):
        assert cal.islands_from_calibration(dag, {"aten.pow::0": 60000.0}, bound) == frozenset()
    assert "aten.pow::0" in cal.islands_from_calibration(
        dag, {"aten.pow::0": 65505.0}, cal.island_bound("float16", 0)
    )


def test_mul_self_square_both_representations():
    """(f) x * x has degree 2 whether listed as [x, x] or deduplicated [x] with 2 tensor args,
    while x * scalar has degree 1."""
    dag = _make_dag({
        "aten.mul::dup": _op("aten::mul", ["input::x", "input::x"], ["sq1"]),
        "aten.mul::dedup": _op(
            "aten::mul",
            ["input::x"],
            ["sq2"],
            {"args": [{"type": "tensor", "tensor_id": "input::x"}, {"type": "tensor", "tensor_id": "input::x"}]},
        ),
        "aten.mul::scalar": _op(
            "aten::mul",
            ["input::x"],
            ["scaled"],
            {"args": [{"type": "tensor", "tensor_id": "input::x"}, {"type": "scalar", "value": 2.0}]},
        ),
    })
    degs = cal.op_degrees(dag)
    assert degs["aten.mul::dup"] == pytest.approx(2.0)
    assert degs["aten.mul::dedup"] == pytest.approx(2.0)
    assert degs["aten.mul::scalar"] == pytest.approx(1.0)

    bound = cal.island_bound("float16", 2)
    pins = cal.islands_from_calibration(
        dag,
        {"aten.mul::dup": 5000.0, "aten.mul::dedup": 5000.0, "aten.mul::scalar": 5000.0},
        bound,
    )
    assert "aten.mul::dup" in pins
    assert "aten.mul::dedup" in pins
    assert "aten.mul::scalar" not in pins


def test_addmm_baddbmm_projections_attention_and_pow_non_scalar():
    """Verify added-term ops (addmm, baddbmm, addbmm, addmv), projections (linear, conv2d,
    dynamic mm), attention reset, bounded ops, leaf metadata, and non-scalar pow."""
    tensors = {
        "w_param": {"is_parameter": True},
        "c_const": {"constant": 1.0},
        "w_src": {"source": "weight"},
        "input::x": {"dtype": "float16"},
        "input::y": {"dtype": "float16"},
    }
    dag = _make_dag({
        # addmm: bias (added, deg 0) + x (1) * w (0) -> 1; with dynamic bias (deg 3) -> max(3, 1) = 3
        "aten.pow::b3": _op("aten::pow", ["input::x"], ["b3"], {"args": [{"type": "tensor", "tensor_id": "input::x"}, {"type": "scalar", "value": 3.0}]}),
        "aten.addmm::w": _op("aten::addmm", ["c_const", "input::x", "w_param"], ["am1"]),
        "aten.addmm::dyn_bias": _op("aten::addmm", ["b3", "input::x", "w_param"], ["am2"]),
        "aten.baddbmm::dyn": _op("aten::baddbmm", ["c_const", "input::x", "input::y"], ["bm1"]),
        "aten.baddbmm::dyn_bias": _op("aten::baddbmm", ["b3", "input::x", "input::y"], ["bm2"]),
        "aten.addmv::w": _op("aten::addmv", ["w_src", "input::x", "w_param"], ["amv1"]),
        # Projections with weight vs two dynamic factors
        "aten.linear::w": _op("aten::linear", ["input::x", "w_param", "c_const"], ["lin_w"]),
        "aten.linear::dyn": _op("aten::linear", ["input::x", "input::y", "c_const"], ["lin_d"]),
        "aten.conv2d::w": _op("aten::conv2d", ["input::x", "w_param", "c_const"], ["conv_w"]),
        "aten.conv2d::dyn": _op("aten::conv2d", ["input::x", "input::y"], ["conv_d"]),
        "aten.mm::dyn": _op("aten::mm", ["input::x", "input::y"], ["mm_d"]),
        # Non-scalar pow keeps base degree
        "aten.pow::tensor_exp": _op("aten::pow", ["input::x"], ["p_ns"], {"exponent": {"type": "tensor", "tensor_id": "input::y"}}),
        # Attention op from _PINNABLE_ATTENTION_OPS resets degree to 1
        "aten._scaled_dot_product_efficient_attention::0": _op(
            "aten::_scaled_dot_product_efficient_attention", ["b3", "bm1", "bm2"], ["attn_out"]
        ),
        # Normalization resets degree to 1
        "aten.native_layer_norm::0": _op("aten::native_layer_norm", ["b3", "w_param"], ["ln_out"]),
        # Bounded op resets degree to 0
        "aten._safe_softmax::0": _op("aten::_safe_softmax", ["b3"], ["sm_out"]),
    }, tensors=tensors)

    degs = cal.op_degrees(dag)
    assert degs["aten.pow::b3"] == pytest.approx(3.0)
    assert degs["aten.addmm::w"] == pytest.approx(1.0)
    assert degs["aten.addmm::dyn_bias"] == pytest.approx(3.0)
    assert degs["aten.baddbmm::dyn"] == pytest.approx(2.0)
    assert degs["aten.baddbmm::dyn_bias"] == pytest.approx(3.0)
    assert degs["aten.addmv::w"] == pytest.approx(1.0)
    assert degs["aten.linear::w"] == pytest.approx(1.0)
    assert degs["aten.linear::dyn"] == pytest.approx(2.0)
    assert degs["aten.conv2d::w"] == pytest.approx(1.0)
    assert degs["aten.conv2d::dyn"] == pytest.approx(2.0)
    assert degs["aten.mm::dyn"] == pytest.approx(2.0)
    assert degs["aten.pow::tensor_exp"] == pytest.approx(1.0)
    assert degs["aten._scaled_dot_product_efficient_attention::0"] == pytest.approx(1.0)
    assert degs["aten.native_layer_norm::0"] == pytest.approx(1.0)
    assert degs["aten._safe_softmax::0"] == pytest.approx(0.0)


def test_aten_aliases_multiply_divide_and_true_divide_use_product_and_quotient_rules():
    """_bare_op_name resolves ATen aliases via canonical_aten: multiply behaves like mul,
    and divide / true_divide behave like div."""
    tensors = {
        "c_const": {"constant": 1.0},
        "input::x": {"dtype": "float16"},
        "input::y": {"dtype": "float16"},
    }
    dag = _make_dag({
        "aten.multiply::0": _op("aten::multiply", ["input::x", "input::y"], ["m1"]),
        "aten.multiply::t": _op("aten::multiply.Tensor", ["input::x", "input::y"], ["m2"]),
        "aten.pow::p3": _op("aten::pow", ["input::x"], ["p3"], {"exponent": 3.0}),
        "aten.divide::q": _op("aten::divide", ["p3", "input::x"], ["q1"]),
        "aten.true_divide::q": _op("aten::true_divide", ["p3", "input::x"], ["q2"]),
        "aten.divide::norm": _op("aten::divide", ["input::x", "input::y"], ["n1"]),
        "aten.true_divide::inv": _op("aten::true_divide", ["c_const", "input::x"], ["inv1"]),
    }, tensors=tensors)
    degs = cal.op_degrees(dag)
    assert degs["aten.multiply::0"] == pytest.approx(2.0)
    assert degs["aten.multiply::t"] == pytest.approx(2.0)
    assert degs["aten.divide::q"] == pytest.approx(2.0)
    assert degs["aten.true_divide::q"] == pytest.approx(2.0)
    assert degs["aten.divide::norm"] == pytest.approx(1.0)
    assert degs["aten.true_divide::inv"] == pytest.approx(-1.0)

    bound = cal.island_bound("float16", 2)  # 16376.0 -> deg 2 bound is 4094.0
    pins = cal.islands_from_calibration(
        dag,
        {
            "aten.multiply::0": 5000.0,
            "aten.multiply::t": 5000.0,
            "aten.divide::q": 5000.0,
            "aten.true_divide::q": 5000.0,
            "aten.divide::norm": 5000.0,
        },
        bound,
    )
    assert "aten.multiply::0" in pins
    assert "aten.multiply::t" in pins
    assert "aten.divide::q" in pins
    assert "aten.true_divide::q" in pins
    assert "aten.divide::norm" not in pins


def test_degree_below_one_keeps_the_linear_16376_threshold():
    """Ops with degree < 1 (0, 0.5, -0.5, -1) keep bound = 16376.0 (never relaxed above or
    tightened below the base bound)."""
    dag = _make_dag({
        "aten.tanh::0": _op("aten::tanh", ["input::x"], ["t"]),
        "aten.sqrt::0": _op("aten::sqrt", ["input::x"], ["sq"]),
        "aten.rsqrt::0": _op("aten::rsqrt", ["input::x"], ["rsq"]),
        "aten.reciprocal::0": _op("aten::reciprocal", ["input::x"], ["rec"]),
    })
    degs = cal.op_degrees(dag)
    assert degs["aten.tanh::0"] == pytest.approx(0.0)
    assert degs["aten.sqrt::0"] == pytest.approx(0.5)
    assert degs["aten.rsqrt::0"] == pytest.approx(-0.5)
    assert degs["aten.reciprocal::0"] == pytest.approx(-1.0)

    bound = cal.island_bound("float16", 2)
    assert bound == pytest.approx(16376.0)
    under = {uid: 16375.0 for uid in dag["ops"]}
    over = {uid: 16377.0 for uid in dag["ops"]}
    assert cal.islands_from_calibration(dag, under, bound) == frozenset()
    assert cal.islands_from_calibration(dag, over, bound) == frozenset(dag["ops"])


def test_constant_and_source_weight_leaves_have_degree_zero():
    """Leaves marked constant (not False/None) or source='weight' carry degree 0, while
    constant=False is still a dynamic leaf (degree 1)."""
    tensors = {
        "c_val": {"constant": 2.5},
        "c_true": {"constant": True},
        "c_false": {"constant": False},
        "w_src": {"source": "weight"},
        "input::x": {"dtype": "float16"},
    }
    dag = _make_dag({
        "aten.mul::const_val": _op("aten::mul", ["input::x", "c_val"], ["mc1"]),
        "aten.mul::const_true": _op("aten::mul", ["input::x", "c_true"], ["mc2"]),
        "aten.mul::const_false": _op("aten::mul", ["input::x", "c_false"], ["mc3"]),
        "aten.mul::src_weight": _op("aten::mul", ["input::x", "w_src"], ["mw"]),
        "aten.add::both_zero": _op("aten::add", ["c_val", "w_src"], ["z"]),
    }, tensors=tensors)
    degs = cal.op_degrees(dag)
    assert degs["aten.mul::const_val"] == pytest.approx(1.0)
    assert degs["aten.mul::const_true"] == pytest.approx(1.0)
    assert degs["aten.mul::const_false"] == pytest.approx(2.0)
    assert degs["aten.mul::src_weight"] == pytest.approx(1.0)
    assert degs["aten.add::both_zero"] == pytest.approx(0.0)


def test_generic_op_takes_max_of_inputs_regardless_of_order():
    """Generic ops take the max of dynamic input degrees, not the first input or the min."""
    tensors = {
        "w_param": {"is_parameter": True},
        "input::x": {"dtype": "float16"},
    }
    dag = _make_dag({
        "aten.pow::p3": _op("aten::pow", ["input::x"], ["p3"], {"exponent": 3.0}),
        "aten.add::low_high": _op("aten::add", ["input::x", "p3"], ["lh"]),
        "aten.add::high_low": _op("aten::add", ["p3", "input::x"], ["hl"]),
        "aten.add::zero_only": _op("aten::add", ["w_param", "w_param"], ["zz"]),
    }, tensors=tensors)
    degs = cal.op_degrees(dag)
    assert degs["aten.add::low_high"] == pytest.approx(3.0)
    assert degs["aten.add::high_low"] == pytest.approx(3.0)
    assert degs["aten.add::zero_only"] == pytest.approx(0.0)


def test_conv_bias_and_native_batch_norm_degrees():
    """Convolution combines a dynamic bias with max(bias, product), and native_batch_norm
    resets degree to 1."""
    tensors = {
        "w_param": {"is_parameter": True},
        "c_const": {"constant": 1.0},
        "input::x": {"dtype": "float16"},
    }
    dag = _make_dag({
        "aten.pow::b3": _op("aten::pow", ["input::x"], ["b3"], {"exponent": 3.0}),
        "aten.conv2d::dyn_bias": _op("aten::conv2d", ["input::x", "w_param", "b3"], ["c1"]),
        "aten.convolution::dyn_bias": _op("aten::convolution", ["input::x", "w_param", "b3"], ["c2"]),
        "aten.conv2d::const_bias": _op("aten::conv2d", ["input::x", "w_param", "c_const"], ["c3"]),
        "aten.native_batch_norm::0": _op("aten::native_batch_norm", ["b3", "w_param", "w_param"], ["bn"]),
    }, tensors=tensors)
    degs = cal.op_degrees(dag)
    assert degs["aten.conv2d::dyn_bias"] == pytest.approx(3.0)
    assert degs["aten.convolution::dyn_bias"] == pytest.approx(3.0)
    assert degs["aten.conv2d::const_bias"] == pytest.approx(1.0)
    assert degs["aten.native_batch_norm::0"] == pytest.approx(1.0)


def test_op_degrees_follows_execution_order_not_dict_order():
    """op_degrees walks dag['execution_order'] even when ops dict keys are in reverse order."""
    ops = {
        "aten.mul::consumer": _op("aten::mul", ["sq", "input::x"], ["cube"]),
        "aten.pow::producer": _op("aten::pow", ["input::x"], ["sq"], {"exponent": 2.0}),
    }
    dag = {
        "ops": ops,
        "execution_order": ["aten.pow::producer", "aten.mul::consumer"],
        "tensors": {"input::x": {"dtype": "float16"}, "sq": {"dtype": "float16"}, "cube": {"dtype": "float16"}},
    }
    degs = cal.op_degrees(dag)
    assert degs["aten.pow::producer"] == pytest.approx(2.0)
    assert degs["aten.mul::consumer"] == pytest.approx(3.0)


def test_islands_from_calibration_follows_execution_order():
    """When `ops` dict order disagrees with `execution_order`, propagation follows `execution_order`."""
    from neurobrix.core.dtype import calibration as cal
    dag = {
        "tensors": {
            "t_in": {"dtype": "float16"},
            "t_mid": {"dtype": "float16"},
            "t_out": {"dtype": "float16"},
        },
        # Consumer intentionally listed BEFORE producer in `ops` dict:
        "ops": {
            "aten.add::consumer": {
                "op_type": "aten::add",
                "input_tensor_ids": ["t_mid", "t_in"],
                "output_tensor_ids": ["t_out"],
            },
            "aten.mm::producer": {
                "op_type": "aten::mm",
                "input_tensor_ids": ["t_in"],
                "output_tensor_ids": ["t_mid"],
            },
        },
        "execution_order": ["aten.mm::producer", "aten.add::consumer"],
    }
    max_abs = {"aten.mm::producer": 50000.0, "aten.add::consumer": 1.0}
    pinned = cal.islands_from_calibration(dag, max_abs, bound=16376.0)
    assert "aten.mm::producer" in pinned
    assert "aten.add::consumer" in pinned, (
        "Consumer reading an over-range tensor must be pinned when execution_order places producer first"
    )
