"""Unit and mutant-killing proofs for the immediate container-fact and op-argument cleanup (#3771).

Covers:
1. RL 22 model-name removal ("janus" rejected by AutoregressiveFactory; technological names kept).
2. Named ContractRefusal on missing/malformed manifest.json, topology.json, topology.flow, family contract,
   weights_index.json (refused when graph.json declares stored weights, {} when stateless or tied-only),
   cmd_inspect (text and --json), calibrate._identity_of, ties_of, SpokenText, front_end_of, and cmd_list stderr reporting.
3. Single canonical op_arguments reading across all 3 recorded forms (positional args, kwargs, named attribute),
   plus absent and explicit null preserving schema default, and symbolic values never read as numbers,
   across both engine branches (PyTorch and zero-Torch Triton).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.components.text_to_phonemes import front_end_of
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.spoken_text import SpokenText
from neurobrix.core.optim.passes.dead_causal_mask import _is_square, _scalar_fill, _triangular_diagonal
from neurobrix.core.optim.passes.rope_fusion import _arg as rope_arg, _halves_of
from neurobrix.core.runtime.capabilities import describe_container_capabilities
from neurobrix.core.runtime.flow_reads import index_of
from neurobrix.core.runtime.graph.moe_fusion import _scalar_args, _topk_selects_largest
from neurobrix.core.runtime.graph.sdpa_layout import _swaps_last_two
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.op_arguments import mul_has_large_scalar, op_argument, positional_scalars
from neurobrix.core.runtime.tied_weights import ties_of
from neurobrix.core.state.recurrent_spec import discover_recurrent_ops


def _valid_manifest(**overrides):
    base = {"model_name": "demo-llm", "nbx_container_version": "0.2", "family": "llm", "license": "apache-2.0"}
    base.update(overrides)
    return base


def test_autoregressive_factory_refuses_janus_model_name():
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.module.autoregressive.factory import AutoregressiveConfigError, AutoregressiveFactory

    assert "janus" not in AutoregressiveFactory._REGISTRY
    assert "VQImageGenerator" in AutoregressiveFactory._REGISTRY
    assert "vq_image" in AutoregressiveFactory._REGISTRY
    with pytest.raises(AutoregressiveConfigError, match="janus"):
        AutoregressiveFactory.create({"_class_name": "janus"})


def test_capabilities_refuses_missing_manifest_topology_flow_and_unknown_family(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ContractRefusal, match="required container file manifest.json"):
        describe_container_capabilities(empty)

    no_topo = tmp_path / "no_topo"
    no_topo.mkdir()
    (no_topo / "manifest.json").write_text(json.dumps(_valid_manifest()), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="required container file topology.json"):
        describe_container_capabilities(no_topo)

    no_flow = tmp_path / "no_flow"
    no_flow.mkdir()
    (no_flow / "manifest.json").write_text(json.dumps(_valid_manifest()), encoding="utf-8")
    (no_flow / "topology.json").write_text(json.dumps({"components": {}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="has no 'flow'"):
        describe_container_capabilities(no_flow)

    no_flow_type = tmp_path / "no_flow_type"
    no_flow_type.mkdir()
    (no_flow_type / "manifest.json").write_text(json.dumps(_valid_manifest()), encoding="utf-8")
    (no_flow_type / "topology.json").write_text(json.dumps({"flow": {}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="topology.json flow has no 'type'"):
        describe_container_capabilities(no_flow_type)

    no_fam = tmp_path / "no_fam"
    no_fam.mkdir()
    (no_fam / "manifest.json").write_text(json.dumps({"model_name": "m"}), encoding="utf-8")
    (no_fam / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive"}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="family"):
        describe_container_capabilities(no_fam)

    bad_fam = tmp_path / "bad_fam"
    bad_fam.mkdir()
    (bad_fam / "manifest.json").write_text(json.dumps(_valid_manifest(family="nonexistent_family")), encoding="utf-8")
    (bad_fam / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive"}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="nonexistent_family"):
        describe_container_capabilities(bad_fam)


@pytest.mark.parametrize("missing_key", ["model_name", "nbx_container_version", "family"])
@pytest.mark.parametrize("as_json", [False, True])
def test_cmd_inspect_refuses_missing_manifest_keys_in_text_and_json(tmp_path, missing_key, as_json):
    from neurobrix.cli.commands.info import _required_manifest, cmd_inspect

    man = _valid_manifest()
    del man[missing_key]
    with pytest.raises(ContractRefusal, match=missing_key):
        _required_manifest(man)

    cdir = tmp_path / f"c_{missing_key}_{as_json}" / "demo-llm"
    (cdir / "components" / "model").mkdir(parents=True)
    (cdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (cdir / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive"}}), encoding="utf-8")

    expected_exc = (ContractRefusal, RuntimeError) if missing_key in ("model_name", "nbx_container_version") else ContractRefusal
    with pytest.raises(expected_exc, match=missing_key):
        cmd_inspect(SimpleNamespace(nbx_path=str(cdir), json=as_json, topology=False, weights=False, licenses=False))


def test_calibrate_identity_of_refuses_missing_model_name_and_family(tmp_path, monkeypatch):
    from neurobrix.cli.commands import calibrate, run as run_cmd
    from neurobrix.nbx import NBXContainer

    cdir = tmp_path / "CanonicalName"
    (cdir / "components" / "model").mkdir(parents=True)
    monkeypatch.setattr(run_cmd, "find_model", lambda m: cdir)

    monkeypatch.setattr(NBXContainer, "load", classmethod(lambda cls, p: SimpleNamespace(get_manifest=lambda: {"family": "llm"})))
    with pytest.raises(ContractRefusal, match="model_name"):
        calibrate._identity_of("slug-dir-name")

    monkeypatch.setattr(NBXContainer, "load", classmethod(lambda cls, p: SimpleNamespace(get_manifest=lambda: {"model_name": "CanonicalName"})))
    with pytest.raises(ContractRefusal, match="family"):
        calibrate._identity_of("slug-dir-name")

    monkeypatch.undo()
    monkeypatch.setattr(run_cmd, "find_model", lambda m: cdir)
    (cdir / "manifest.json").write_text(json.dumps(_valid_manifest(model_name="CanonicalName")), encoding="utf-8")
    assert calibrate._identity_of("slug-dir-name") == ("llm", "CanonicalName")


def test_cmd_list_reports_damaged_manifest_on_stderr_without_stopping_listing(tmp_path, monkeypatch, capsys):
    from neurobrix.cli.commands import registry

    cache_dir = tmp_path / "cache"
    store_dir = tmp_path / "store"
    good = cache_dir / "GoodModel"
    (good / "components" / "m").mkdir(parents=True)
    (good / "manifest.json").write_text(json.dumps(_valid_manifest(model_name="GoodModel")), encoding="utf-8")

    bad = cache_dir / "BrokenModel"
    (bad / "components" / "m").mkdir(parents=True)
    (bad / "manifest.json").write_text("{corrupt-json", encoding="utf-8")

    monkeypatch.setattr(registry, "_cache_dir", lambda: cache_dir)
    monkeypatch.setattr(registry, "_store_dir", lambda: store_dir)

    registry.cmd_list(SimpleNamespace(json=False, store=False))
    captured = capsys.readouterr()
    assert "GoodModel" in captured.out
    assert "BrokenModel" in captured.err


def test_ties_of_and_flow_reads_index_of_refuse_missing_files_when_required(tmp_path):
    # Synthetic None cache_path -> {}
    assert ties_of(None, "lm") == {}
    assert ties_of(str(tmp_path), None) == {}

    # Real cache_path missing topology.json -> ContractRefusal naming topology.json
    with pytest.raises(ContractRefusal, match="topology.json"):
        ties_of(str(tmp_path), "lm")

    # QA Point 1: stateless component (no graph.json or 0-param graph.json or all-tied graph.json) -> {}
    (tmp_path / "topology.json").write_text(
        json.dumps({
            "flow": {"type": "autoregressive"},
            "components": {
                "tied_head": {"tied_weights": [{"param": "w", "source_component": "lm", "source_weight": "tok"}]},
                "lm": {},
            },
        }),
        encoding="utf-8",
    )
    assert index_of(tmp_path)("scheduler") == {}

    zero_param_dir = tmp_path / "components" / "stateless_graph"
    zero_param_dir.mkdir(parents=True)
    (zero_param_dir / "graph.json").write_text(
        json.dumps({"tensors": {"x": {"is_parameter": False}}, "ops": {}}), encoding="utf-8"
    )
    assert index_of(tmp_path)("stateless_graph") == {}

    tied_dir = tmp_path / "components" / "tied_head"
    tied_dir.mkdir(parents=True)
    (tied_dir / "graph.json").write_text(
        json.dumps({"tensors": {"param::w": {"name": "w", "is_parameter": True}}, "ops": {}}), encoding="utf-8"
    )
    assert index_of(tmp_path)("tied_head") == {}

    # Component whose graph declares untied weights WITHOUT weights_index.json -> ContractRefusal naming weights_index.json!
    lm_dir = tmp_path / "components" / "lm"
    lm_dir.mkdir(parents=True)
    (lm_dir / "graph.json").write_text(
        json.dumps({"tensors": {"param::tok": {"name": "tok", "is_parameter": True}}, "ops": {}}), encoding="utf-8"
    )
    with pytest.raises(ContractRefusal, match="components/lm/weights_index.json"):
        index_of(tmp_path)("lm")

    # Malformed weights_index.json without "tensors" dict -> ContractRefusal naming "tensors"
    (lm_dir / "weights_index.json").write_text(json.dumps({"wrong_key": {}}), encoding="utf-8")
    with pytest.raises(ContractRefusal, match="tensors"):
        index_of(tmp_path)("lm")


def test_spoken_text_and_front_end_of_refuse_missing_topology_flow(tmp_path):
    with pytest.raises(ContractRefusal, match="has no 'flow'"):
        front_end_of({}, tmp_path)
    with pytest.raises(ContractRefusal, match="flow"):
        front_end_of({"flow": []}, tmp_path)

    class _DummySpoken(SpokenText):
        pass

    inst = _DummySpoken()
    inst.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={}, defaults={}),
        variable_resolver=SimpleNamespace(resolved={}),
        nbx_path_str=str(tmp_path),
    )
    with pytest.raises(ContractRefusal, match="has no 'flow'"):
        inst.execute()


@pytest.mark.parametrize("form", ["args", "kwargs", "named"])
def test_op_arguments_unification_across_all_three_recorded_forms(form):
    def _attrs(name: str, pos: int, wrapped: dict, pad_tensors: int):
        if form == "args":
            return {"args": [{"type": "tensor", "tensor_id": f"t{i}"} for i in range(pad_tensors)] + [wrapped]}
        if form == "kwargs":
            return {"kwargs": {name: wrapped}}
        return {name: wrapped}

    # 1. sdpa_layout._swaps_last_two (dim0=1, dim1=2 on rank-4 tensor)
    tensors = {"q": {"shape": [1, 8, 16, 64]}}
    if form == "args":
        tr_op = {"attributes": {"args": [{"type": "tensor", "tensor_id": "q"}, {"type": "scalar", "value": -2}, {"type": "scalar", "value": -1}]}}
    elif form == "kwargs":
        tr_op = {"attributes": {"kwargs": {"dim0": {"type": "scalar", "value": 2}, "dim1": {"type": "scalar", "value": 3}}}}
    else:
        tr_op = {"attributes": {"dim0": 2, "dim1": 3}}
    assert _swaps_last_two(tensors, tr_op, "q") is True
    # Symbolic axis is never read as an int
    sym_tr = {"attributes": {"kwargs": {"dim0": {"type": "symbol", "id": "s0"}, "dim1": {"type": "scalar", "value": 3}}}}
    assert _swaps_last_two(tensors, sym_tr, "q") is False

    # 2. dead_causal_mask (_triangular_diagonal and _is_square)
    tril_0 = {"attributes": _attrs("diagonal", 1, {"type": "scalar", "value": 0}, 1)}
    tril_1 = {"attributes": _attrs("diagonal", 1, {"type": "scalar", "value": 1}, 1)}
    assert _triangular_diagonal(tril_0) == 0
    assert _triangular_diagonal(tril_1) == 1
    ones_sq = {"attributes": _attrs("size", 0, {"type": "list", "value": [16, 16]}, 0)}
    assert _is_square(ones_sq) is True
    st_op = {"s0": {"op_type": "aten::scalar_tensor", "attributes": _attrs("s", 0, {"type": "scalar", "value": -1e9}, 0)}}
    assert _scalar_fill(st_op, "s0") == -1e9
    st_sym = {"s0": {"op_type": "aten::scalar_tensor", "attributes": _attrs("s", 0, {"type": "symbol", "id": "sym0"}, 0)}}
    assert _scalar_fill(st_sym, "s0") is None

    # 3. rope_fusion._arg & _halves_of
    s_left = {"attributes": _attrs("end", 3, {"type": "scalar", "value": 32}, 3)}
    assert rope_arg(s_left, 3, "end", None) == 32

    # 4. moe_fusion._topk_selects_largest
    tk_false = {"attributes": _attrs("largest", 3, {"type": "scalar", "value": False}, 3)}
    assert _topk_selects_largest(tk_false) is False

    # 5. runtime_widths mul_has_large_scalar (both branches share this exact reader)
    mul_big = _attrs("other", 1, {"type": "scalar", "value": -2.5}, 1)
    mul_small = _attrs("other", 1, {"type": "scalar", "value": 0.5}, 1)
    assert mul_has_large_scalar(mul_big) is True
    assert mul_has_large_scalar(mul_small) is False


def test_absent_and_null_keep_default_and_symbolic_is_never_a_number():
    """QA Point 2: absent and explicit null keep the op's default; symbolic values are never read as numbers."""
    # rope_fusion: start=None (or scalar None) and step=None in args take schema defaults 0 and 1!
    left = {"attributes": {"args": [
        {"type": "tensor", "tensor_id": "x"},
        {"type": "scalar", "value": -1},
        {"type": "scalar", "value": None},
        {"type": "scalar", "value": 4},
        None,
    ]}}
    right = {"attributes": {"args": [
        {"type": "tensor", "tensor_id": "x"},
        None,
    ], "kwargs": {"dim": -1, "start": 4, "end": 8, "step": None}}}
    cat = {"attributes": {"args": [{"type": "tensor_tuple", "tensor_ids": ["a", "b"]}, {"type": "scalar", "value": -1}]}}
    assert _halves_of([1, 2, 16, 8], left, right, cat) is True

    assert _triangular_diagonal({"attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, None]}}) == 0
    assert _triangular_diagonal({"attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "scalar", "value": None}]}}) == 0

    # Symbolic end/start in rope_fusion -> False (never read as int)
    sym_left = {"attributes": {"kwargs": {"dim": -1, "start": {"type": "symbol", "id": "s0"}, "end": 4, "step": None}}}
    assert _halves_of([1, 2, 16, 8], sym_left, right, cat) is False

    # Symbolic scalar in mul_has_large_scalar -> False, bool True -> False
    assert mul_has_large_scalar({"kwargs": {"other": {"type": "symbol", "id": "s0"}}}) is False
    assert mul_has_large_scalar({"kwargs": {"other": {"type": "scalar", "value": True}}}) is False
    assert mul_has_large_scalar({"args": [{"type": "tensor"}, {"type": "list", "value": 3.0}]}) is False

    # Symbolic largest in _topk_selects_largest -> ValueError
    with pytest.raises(ValueError, match="not a bool"):
        _topk_selects_largest({"attributes": {"kwargs": {"largest": {"type": "symbol", "id": "s0"}}}})
    assert _topk_selects_largest({"attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "scalar", "value": 2}, {"type": "scalar", "value": -1}, None]}}) is True

    # op_arguments.view_arguments: null on defaulted arg ('dim'=0, 'step'=1 on slice) uses default;
    # null or symbolic on required arg ('dim' on narrow, 'stride' on as_strided) refuses by name!
    from neurobrix.core.runtime.op_arguments import view_arguments

    assert view_arguments("u0", "aten::slice", {"args": [{"type": "tensor", "tensor_id": "x"}, None, None, None, {"type": "scalar", "value": None}]}) == {"dim": 0, "step": 1}
    with pytest.raises(RuntimeError, match="not a number"):
        view_arguments("u1", "aten::narrow", {"args": [{"type": "tensor", "tensor_id": "x"}, None]})
    with pytest.raises(RuntimeError, match="not a number"):
        view_arguments("u2", "aten::slice", {"kwargs": {"dim": {"type": "symbol", "id": "s0"}}})
    with pytest.raises(RuntimeError, match="not a number"):
        view_arguments("u3", "aten::as_strided", {"kwargs": {"stride": {"type": "list", "value": [16, {"type": "symbol", "id": "s1"}]}}})

    # recurrent_spec: conv1d with kwargs/nulls discovers depthwise causal conv, symbolic groups rejected
    dag_kw = {
        "tensors": {
            "x": {"shape": [1, 4, 16]},
            "w": {"shape": [4, 1, 3], "is_parameter": True},
            "c_out": {"shape": [1, 4, 18]},
            "s_out": {"shape": [1, 4, 16]},
            "q": {"shape": [1, 2, 16, 2]},
            "k": {"shape": [1, 2, 16, 2]},
            "v": {"shape": [1, 2, 16, 2]},
            "g": {"shape": [1, 2, 16]},
            "b": {"shape": [1, 2, 16]},
            "gdr_out": {"shape": [1, 2, 16, 2]},
        },
        "ops": {
            "conv": {
                "op_type": "aten::conv1d",
                "input_tensor_ids": ["x", "w"],
                "output_tensor_ids": ["c_out"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "x"}, {"type": "tensor", "tensor_id": "w"}, None, None], "kwargs": {"padding": 2, "dilation": None, "groups": 4}},
            },
            "sl": {
                "op_type": "aten::slice",
                "input_tensor_ids": ["c_out"],
                "output_tensor_ids": ["s_out"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "c_out"}, {"type": "scalar", "value": 2}, {"type": "scalar", "value": 0}, {"type": "scalar", "value": 16}]},
            },
            "gdr": {
                "op_type": "custom::gated_delta_rule",
                "input_tensor_ids": ["s_out", "k", "v", "g", "b"],
                "output_tensor_ids": ["gdr_out"],
                "attributes": {"kwargs": {"qk_l2norm": True, "eps": 1e-6, "scale": 0.5}},
            },
        },
        "execution_order": ["conv", "sl", "gdr"],
    }
    spec = discover_recurrent_ops(dag_kw)
    assert len(spec.conv_ops) == 1 and spec.conv_ops[0].channels == 4
    dag_kw["ops"]["conv"]["attributes"]["kwargs"]["groups"] = {"type": "symbol", "id": "s_g"}
    assert len(discover_recurrent_ops(dag_kw).conv_ops) == 0


def test_both_branches_runtime_widths_mul_overflow_guard_and_triton_zero_torch():
    from neurobrix.pytorch.prism.runtime_widths import _Rules as PyWidths
    from neurobrix.triton.prism.runtime_widths import _Rules as TrWidths

    op_kw = {"op_type": "aten::mul", "input_tensor_ids": ["x"], "attributes": {"kwargs": {"other": {"type": "scalar", "value": 2.0}}}}
    op_sym = {"op_type": "aten::mul", "input_tensor_ids": ["x"], "attributes": {"kwargs": {"other": {"type": "symbol", "id": "s0"}}}}
    for cls in (PyWidths, TrWidths):
        dummy = SimpleNamespace(c="float16")
        assert cls.guarded_mul(dummy, op_kw, "mul", [("x", "float16", False)]) is True
        assert cls.guarded_mul(dummy, op_sym, "mul", [("x", "float16", False)]) is False

    # RL 2: importing every core/ and triton/ module touched here under torch=None succeeds
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3] / "src")
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import neurobrix.core.runtime.capabilities; "
        "import neurobrix.core.runtime.tied_weights; "
        "import neurobrix.core.runtime.flow_reads; "
        "import neurobrix.core.runtime.op_arguments; "
        "import neurobrix.core.state.recurrent_spec; "
        "import neurobrix.core.runtime.graph.moe_fusion; "
        "import neurobrix.core.runtime.graph.sdpa_layout; "
        "import neurobrix.core.optim.passes.dead_causal_mask; "
        "import neurobrix.core.optim.passes.rope_fusion; "
        "import neurobrix.triton.prism.runtime_widths"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
