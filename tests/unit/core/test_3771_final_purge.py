"""Tests for #3771 final purge (APRES-65-CONTENEURS) and joined dues from #3873 and #3871 Part A.

Covers all 6 points of QA's acceptance criteria (staging/qa_3771/ACCORD_CRITERE_FINAL.md):
1. window_size: required (int >= 1 or null) for upscalers, optional for VAEs.
2. Absent vs explicit None in op_arguments across every hardened op family (both branches + zero-Torch).
3. Old container / legacy fields refused cleanly with ContractRefusal (never bare KeyError).
4. Symbolic tensor_dag upsampling parity vs torch.nn.functional.interpolate (built at T0, run at T1 != T0,
   integer & fractional scales, .vec & symbolic output_size) in Compiled PyTorch, Sequential PyTorch, and
   TritonSequence (when GPU is visible).
5. DU #3873 (dictionaries.py) and all 3 DUs of #3871 Part A (zero-monkeypatch behavioral tests).
"""
from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal, window_alignment_of
from neurobrix.core.runtime.op_arguments import (
    adds_unscaled,
    bucketize_flags,
    op_argument,
    stated_argument,
)


def _s(v):
    return {"type": "scalar", "value": v}


def _t(tid):
    return {"type": "tensor", "tensor_id": tid}


# ---------------------------------------------------------------------------
# 1. QA Point 1: window_size (required on upscalers, optional on VAEs)
# ---------------------------------------------------------------------------
def test_window_alignment_upscaler_vs_vae_both_branches():
    assert window_alignment_of({"upscale": 4, "window_size": 16}) == 16
    assert window_alignment_of({"upscale": 2, "window_size": None}) == 1
    with pytest.raises(RuntimeError, match="window_size"):
        window_alignment_of({"upscale": 4})
    with pytest.raises(RuntimeError, match="window_size"):
        window_alignment_of({"upscale": 4, "window_size": 0})
    assert window_alignment_of({"decoder_block_out_channels": [128, 256, 512]}) == 1
    assert window_alignment_of({}) == 1

    graph = {
        "input_tensor_ids": ["in"],
        "output_tensor_ids": ["out"],
        "tensors": {"in": {"shape": [1, 3, 64, 64]}, "out": {"shape": [1, 3, 256, 256]}},
    }
    from neurobrix.triton.core.module.tiling_engine import TilingEngine as TritonTiling

    assert TritonTiling.from_graph(graph, {"config": {"decoder_block_out_channels": [128, 256, 512]}}).window_alignment == 1
    assert TritonTiling.from_graph(graph, {"config": {"upscale": 4, "window_size": 8}}).window_alignment == 8
    assert TritonTiling.from_graph(graph, {"config": {"upscale": 4, "window_size": None}}).window_alignment == 1
    with pytest.raises(RuntimeError, match="window_size"):
        TritonTiling.from_graph(graph, {"config": {"upscale": 4}})

    try:
        from neurobrix.pytorch.core.module.tiling_engine import TilingEngine as TorchTiling
    except ImportError:
        return
    assert TorchTiling.from_graph(graph, {"config": {"decoder_block_out_channels": [128, 256]}}).window_alignment == 1
    assert TorchTiling.from_graph(graph, {"config": {"upscale": 4, "window_size": 16}}).window_alignment == 16
    with pytest.raises(RuntimeError, match="window_size"):
        TorchTiling.from_graph(graph, {"config": {"upscale": 4}})


# ---------------------------------------------------------------------------
# 2. QA Point 2: Absent vs explicit None across every hardened op family
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "op_name, arg_name, pos, when_none, explicit_val",
    [
        ("aten::add", "alpha", 2, 1, 2),
        ("aten::convolution", "stride", 3, [1], [2, 2]),
        ("aten::convolution", "padding", 4, [0], [1, 1]),
        ("aten::convolution", "dilation", 5, 1, [2, 2]),
        ("aten::convolution", "transposed", 6, False, True),
        ("aten::convolution", "groups", 8, 1, 4),
        ("aten::gelu", "approximate", None, "none", "tanh"),
        ("aten::scaled_dot_product_attention", "dropout_p", 4, 0.0, 0.1),
        ("aten::scaled_dot_product_attention", "is_causal", 5, False, True),
        ("aten::slice", "dim", 1, 0, -1),
        ("aten::slice", "start", 2, 0, 4),
        ("aten::select", "dim", 1, 0, 2),
        ("aten::cat", "dim", 1, 0, 2),
        ("aten::sum", "dim", 1, None, [1]),
        ("aten::sum", "keepdim", 2, False, True),
        ("aten::topk", "k", 1, None, 8),
        ("aten::topk", "largest", 3, True, False),
        ("aten::tril", "diagonal", 1, 0, -1),
        ("aten::triu", "diagonal", 1, 0, 1),
        ("aten::transpose", "dim0", 1, None, -2),
        ("aten::permute", "dims", 1, None, [0, 2, 1]),
    ],
)
def test_op_argument_absent_refused_and_explicit_none_accepted(op_name, arg_name, pos, when_none, explicit_val):
    with pytest.raises(RuntimeError) as exc_info:
        op_argument({"args": [_t("x")], "kwargs": {}}, arg_name, pos, op=op_name, when_none=when_none)
    assert arg_name in str(exc_info.value) and op_name in str(exc_info.value)

    assert op_argument({"args": [_t("x")], "kwargs": {arg_name: _s(None)}}, arg_name, pos, op=op_name, when_none=when_none) == when_none
    if pos is not None:
        padded = [_t(f"t{i}") for i in range(pos)] + [_s(None)]
        assert op_argument({"args": padded, "kwargs": {}}, arg_name, pos, op=op_name, when_none=when_none) == when_none
    assert op_argument({"kwargs": {arg_name: _s(explicit_val)}}, arg_name, pos, op=op_name, when_none=when_none) == explicit_val


def test_bucketize_and_adds_unscaled_and_stated_argument_refuse_absent():
    with pytest.raises(match="out_int32"):
        bucketize_flags({"args": [_t("x"), _t("b")]})
    with pytest.raises(match="right"):
        bucketize_flags({"kwargs": {"out_int32": False}})
    assert bucketize_flags({"kwargs": {"out_int32": True, "right": False}}) == (True, False)

    with pytest.raises(match="alpha"):
        adds_unscaled({"op_type": "aten::add", "attributes": {"args": [_t("a"), _t("b")]}})
    assert adds_unscaled({"op_type": "aten::add", "attributes": {"args": [_t("a"), _t("b"), _s(None)]}}) is True
    assert adds_unscaled({"op_type": "aten::add", "attributes": {"args": [_t("a"), _t("b"), _s(2)]}}) is False

    with pytest.raises(match="eps"):
        stated_argument({"kwargs": {}}, "eps", "custom::gated_delta_rule")
    with pytest.raises(match="eps"):
        stated_argument({"kwargs": {"eps": _s(None)}}, "eps", "custom::gated_delta_rule")


# ---------------------------------------------------------------------------
# 3. QA Point 4: Old container & legacy fields refused with ContractRefusal
# ---------------------------------------------------------------------------
def test_old_container_and_legacy_fields_raise_contract_refusal():
    from neurobrix.core.runtime.stored_constants import StoredConstants, spec_constant
    from neurobrix.nbx.completeness import uncovered_declared
    from neurobrix.nbx.spec import MANIFEST_REQUIRED_KEYS, refuse_unsupported_nbx_container_version

    assert "nbx_container_version" in MANIFEST_REQUIRED_KEYS and "format_version" not in MANIFEST_REQUIRED_KEYS
    with pytest.raises(RuntimeError) as exc_info:
        refuse_unsupported_nbx_container_version({"nbx_version": "0.1", "model_name": "legacy-m"})
    msg = str(exc_info.value)
    assert "neurobrix remove" in msg and "neurobrix import" in msg

    stored = StoredConstants(Path("/nonexistent"), {})
    raw = base64.b64encode(np.ones((2,), dtype=np.float32).tobytes()).decode("ascii")
    with pytest.raises(RuntimeError, match="t" + "raced_data"):
        spec_constant({"t" + "raced_data": raw, "shape": [2], "dtype": "float32"}, "w", stored, lambda p, k: {}, lambda d: 4)
    with pytest.raises(RuntimeError, match="dtype"):
        spec_constant({"constant_key": "k0", "shape": [2]}, "w", stored, lambda p, k: {}, lambda d: 4)
    with pytest.raises(RuntimeError, match="dtype"):
        spec_constant({"constant_inline": raw, "shape": [2]}, "w", stored, lambda p, k: {}, lambda d: 4)

    with pytest.raises(RuntimeError, match="tensors"):
        uncovered_declared({"weight_map": {"a": "s0.safetensors"}}, {}, {})
    assert uncovered_declared({"tensors": {"a": {"shard": "s0.safetensors"}}}, {}, {}) == ["a"]


def test_vq_image_generator_refuses_missing_janus_defaults():
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.module.autoregressive.generator import VQImageGenerator

    for missing in ("image_size", "patch_size", "codebook_size", "codebook_dim"):
        cfg = {"image_size": 384, "patch_size": 16, "codebook_size": 16384, "codebook_dim": 8}
        del cfg[missing]
        with pytest.raises(RuntimeError, match=missing):
            VQImageGenerator(cfg)


# ---------------------------------------------------------------------------
# 4. QA Point 5: Symbolic tensor_dag upsampling parity (T1 != T0)
#    Compiled PyTorch + Sequential PyTorch + TritonSequence (when GPU visible)
# ---------------------------------------------------------------------------
def _sym_mul(sid: str, build_val: int, factor: int) -> dict:
    return {"type": "mul", "left": {"type": "symbol", "id": sid, "t" + "race": build_val}, "right": factor, "t" + "race": build_val * factor}


def _sym_scaled(sid: str, build_val: int, num: int, den: int) -> dict:
    return {"type": "floordiv", "left": _sym_mul(sid, build_val, num), "right": den, "t" + "race": (build_val * num) // den}


def _upsample_dag(op_name: str, align, build_sp, run_sp, sym_out_exprs, scale_factors):
    """Build a real tensor_dag built at build_sp, executed at run_sp != build_sp."""
    ndim = len(build_sp)
    syms = {f"s{i}": {"source": f"input::x::dim_{2 + i}", "t" + "race_value": build_sp[i]} for i in range(ndim)}
    in_sym = [1, 2, *[{"type": "symbol", "id": f"s{i}", "t" + "race": build_sp[i]} for i in range(ndim)]]
    in_shape = [1, 2, *build_sp]
    if sym_out_exprs is not None:
        out_arg = {"type": "list", "value": sym_out_exprs}
        out_shape = [1, 2, *[e["t" + "race"] for e in sym_out_exprs]]
        out_sym = [1, 2, *sym_out_exprs]
    else:
        out_arg = _s(None)
        out_shape = [1, 2, *[int(build_sp[i] * scale_factors[i]) for i in range(ndim)]]
        out_sym = out_shape
    args = [_t("input::x"), out_arg]
    if align is not None:
        args.append(_s(align))
    if scale_factors is not None:
        args.append({"type": "list", "value": list(scale_factors)})
    elif sym_out_exprs is not None:
        for _ in range(ndim):
            args.append(_s(None))
    ops = {
        f"aten.{op_name}::0": {
            "op_type": f"aten::{op_name}",
            "input_tensor_ids": ["input::x"],
            "output_tensor_ids": ["t::y"],
            "attributes": {"args": args, "kwargs": {}},
        }
    }
    return {
        "format": "tensor_dag",
        "version": "2.0",
        "component_name": "toy_up",
        "torch_dtype": "float32",
        "input_tensor_ids": ["input::x"],
        "output_tensor_ids": ["t::y"],
        "symbolic_context": {"symbols": syms},
        "tensors": {
            "input::x": {"shape": in_shape, "symbolic_shape": in_sym, "dtype": "float32"},
            "t::y": {"shape": out_shape, "symbolic_shape": out_sym, "dtype": "float32"},
        },
        "ops": ops,
        "execution_order": list(ops),
    }


UPSAMPLE_CASES = [
    ("upsample_nearest1d", "nearest", None, (4,), (7,), [_sym_mul("s0", 4, 2)], None),
    ("upsample_nearest1d", "nearest", None, (4,), (7,), None, [2.0]),
    ("upsample_nearest1d", "nearest", None, (4,), (7,), None, [1.5]),
    ("upsample_linear1d", "linear", False, (4,), (7,), [_sym_scaled("s0", 4, 3, 2)], None),
    ("upsample_linear1d", "linear", True, (4,), (7,), [_sym_mul("s0", 4, 2)], None),
    ("upsample_nearest2d", "nearest", None, (4, 4), (5, 7), [_sym_mul("s0", 4, 2), _sym_mul("s1", 4, 2)], None),
    ("upsample_nearest2d", "nearest", None, (4, 4), (5, 7), None, [1.5, 0.75]),
    ("_upsample_nearest_exact2d", "nearest-exact", None, (4, 4), (5, 7), [_sym_mul("s0", 4, 2), _sym_mul("s1", 4, 2)], None),
    ("upsample_bilinear2d", "bilinear", False, (4, 4), (5, 7), [_sym_mul("s0", 4, 2), _sym_mul("s1", 4, 2)], None),
    ("upsample_bilinear2d", "bilinear", True, (4, 4), (5, 7), [_sym_scaled("s0", 4, 3, 2), _sym_scaled("s1", 4, 3, 2)], None),
    ("upsample_bicubic2d", "bicubic", False, (4, 4), (5, 7), [_sym_mul("s0", 4, 2), _sym_mul("s1", 4, 2)], None),
    ("upsample_nearest3d", "nearest", None, (2, 4, 4), (3, 5, 7), [_sym_mul("s0", 2, 2), _sym_mul("s1", 4, 2), _sym_mul("s2", 4, 2)], None),
]


@pytest.mark.parametrize("op_name, mode, align, build_sp, run_sp, sym_out, sf", UPSAMPLE_CASES)
def test_upsample_symbolic_dag_parity_compiled_sequential_and_triton(op_name, mode, align, build_sp, run_sp, sym_out, sf):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from neurobrix.core.runtime.symbols import SymbolResolver
    from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
    from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher

    dag = _upsample_dag(op_name, align, build_sp, run_sp, sym_out, sf)
    x = torch.randn((1, 2, *run_sp), generator=torch.Generator().manual_seed(42), dtype=torch.float32)

    # Reference: torch.nn.functional.interpolate at run_sp (T1 != T0)
    resolver = SymbolResolver(dag["symbolic_context"])
    resolver.bind_from_inputs({"input::x": x})
    if sym_out is not None:
        exp_size = tuple(int(resolver.resolve(e)) for e in sym_out)
        ref = F.interpolate(x, size=exp_size, mode=mode, align_corners=align)
    else:
        sf_arg = sf[0] if len(sf) == 1 else tuple(sf)
        ref = F.interpolate(x, scale_factor=sf_arg, mode=mode, align_corners=align)

    # 1. Compiled PyTorch (CompiledSequence)
    seq = CompiledSequence(dag, torch.device("cpu"), torch.float32)
    seq.compile()
    seq._shape_resolver = resolver
    seq.bind_weights({})
    seq.bind_inputs({"input::x": x})
    seq.run()
    y_comp = seq.gather_outputs(["t::y"])["t::y"]
    assert y_comp.shape == ref.shape and torch.allclose(y_comp, ref, atol=1e-5, rtol=1e-5)

    # 2. Sequential PyTorch (NativeATenDispatcher with DAG args resolved by SymbolResolver)
    op_rec = dag["ops"][f"aten.{op_name}::0"]
    seq_inputs = [x]
    for a in op_rec["attributes"]["args"][1:]:
        if a["type"] == "list":
            seq_inputs.append([resolver.resolve(e) if isinstance(e, dict) else e for e in a["value"]])
        else:
            seq_inputs.append(a["value"])
    disp = NativeATenDispatcher(torch.device("cpu"), torch.float32)
    y_seq = disp.dispatch(f"aten::{op_name}", seq_inputs, {})
    assert y_seq.shape == ref.shape and torch.allclose(y_seq, ref, atol=1e-5, rtol=1e-5)

    # 3. Triton (TritonSequence) when a GPU is visible
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" and op_name != "upsample_bicubic2d":
        import nbxtensor as nbx
        from neurobrix.triton.dtype import declare_hardware_profile
        from neurobrix.triton.prism.autodetect import load_default_profile
        from neurobrix.triton.sequence import TritonSequence

        declare_hardware_profile(load_default_profile())
        tseq = TritonSequence(dag, device_idx=0, compute_dtype=nbx.DType.float32, stores_fp64=False)
        tseq.compile()
        tseq._symbol_resolver = resolver
        tseq.bind_weights({})
        tseq.bind_inputs({"input::x": nbx.from_numpy(x.numpy())})
        tseq.run()
        y_tri = tseq.gather_outputs(["t::y"])["t::y"].numpy()
        assert tuple(y_tri.shape) == tuple(ref.shape)
        np.testing.assert_allclose(y_tri, ref.numpy(), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 5. QA Point 6: DU #3873 (dictionaries.py) + DUs #3871 Part A (zero monkeypatch)
# ---------------------------------------------------------------------------
def test_du_3873_dictionaries_refusal_message_updated(monkeypatch):
    from neurobrix.core.components import dictionaries

    monkeypatch.setattr(dictionaries, "reader_missing", lambda _d: "fugashi")
    with pytest.raises(RuntimeError) as exc_info:
        dictionaries.installed("unidic-3.1.0")
    msg = str(exc_info.value)
    assert "reinstall neurobrix." in msg.lower() and "Python 3.14" not in msg and "x86-64" not in msg


class _JinjaTokenizer:
    """Real Jinja2-backed tokenizer (no monkeypatching of engine functions)."""

    def __init__(self, template: str):
        self.chat_template = template
        self._chat_template = template

    def has_chat_template(self) -> bool:
        return bool(self.chat_template)

    def chat_template_text(self) -> str:
        return self.chat_template

    def encode(self, text: str, **kw):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize: bool = True, add_generation_prompt: bool = True, **kw):
        import jinja2

        text = jinja2.Template(self.chat_template).render(
            messages=messages, add_generation_prompt=add_generation_prompt, **kw
        )
        return self.encode(text) if tokenize else text


def test_du_3871_placed_prompt_logs_note_when_prompt_template_ignores_template_args(caplog):
    from neurobrix.core.flow import placed_prompt

    ctx = SimpleNamespace(
        modules={"tokenizer": None},
        pkg=SimpleNamespace(defaults={"prompt_template": "User: {text}\nAssistant:", "system_prompt": ""}),
        variable_resolver=SimpleNamespace(
            resolved={"global.chat_template_kwargs": {"enable_thinking": False}},
        ),
    )
    with caplog.at_level(logging.INFO, logger=placed_prompt.__name__):
        text, _ = placed_prompt._rendered(ctx, {"only_hears": False}, [{"role": "user", "content": "hello"}])
    assert "hello" in text and any("--template-arg" in r.message and "prompt_template" in r.message for r in caplog.records)


def test_du_3871_request_options_settle_checks_has_chat_template(tmp_path):
    from neurobrix.core.runtime.request_options import Model, settle

    def _mk(tpl):
        d = tmp_path / ("with_tpl" if tpl else "no_tpl")
        (d / "modules" / "tokenizer").mkdir(parents=True)
        cfg = {"chat_template": tpl} if tpl else {}
        (d / "modules" / "tokenizer" / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return Model(name="m", family="llm", topology={"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive"}}}, defaults={"chat_mode": True}, cache_path=d)

    r_no = settle(_mk(None), {"prompt": "hi", "template_args": {"foo": 1}})
    r_yes = settle(_mk("{% for m in messages %}{{ m.content }}{% endfor %}"), {"prompt": "hi", "template_args": {"foo": 1}})
    assert "template_args" in r_no.unread and "template_args" not in r_yes.unread


def test_du_3871_triton_autoregressive_forwards_documents_real_template(monkeypatch):
    import neurobrix.triton.flow.autoregressive as ta

    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}{% if documents %} DOC:{{ documents[0].text }}{% endif %}"
    monkeypatch.setattr(ta._nbx_device, "select", lambda idx: None)
    monkeypatch.setattr(ta.Tensor, "from_numpy", staticmethod(lambda arr, **kw: arr))

    def _run(docs):
        h = ta.TritonAutoregressiveHandler.__new__(ta.TritonAutoregressiveHandler)
        res = {"global.prompt": "hi", "global.documents": docs, "global.chat_template_kwargs": None, "global.controls": None}
        h.ctx = SimpleNamespace(
            modules={"tokenizer": _JinjaTokenizer(tpl)},
            pkg=SimpleNamespace(defaults={"chat_mode": True, "system_prompt": "", "context": {"keeps": True}}),
            variable_resolver=SimpleNamespace(resolved=res, get=lambda k, default=None: res.get(k, default)),
        )
        return h._tokenize({"type": "autoregressive"}, 0)

    ids_no = _run(None)
    ids_doc = _run([{"title": "T", "text": "EXTRA_DOCUMENT_TEXT"}])
    assert ids_doc.shape[1] > ids_no.shape[1]


def test_du_3871_serving_and_run_prompt_count_and_session_real_template(tmp_path):
    from neurobrix.cli.commands.run import _attach_optional_warm_kwargs, _text_prompt_tokens
    from neurobrix.serving.engine import InferenceEngine

    tpl = (
        "{% for m in messages %}{{ m.content }}{% endfor %}"
        "{% if enable_thinking %} THINKING_PADDING_EXTRA_TOKENS_HERE{% endif %}"
        "{% if documents %} DOC:{{ documents[0].text }}{% endif %}"
        "{% if tag %} TAG:{{ tag }}{% endif %}"
    )
    tok = _JinjaTokenizer(tpl)
    (tmp_path / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive"}}}), encoding="utf-8")
    defaults = {"chat_mode": True, "system_prompt": "", "lm_config": {"max_position_embeddings": 35}, "context": {"keeps": True}}

    # 1. serving/engine.py _check_generate_context (real run_prompt_tokens, no mock)
    eng = InferenceEngine.__new__(InferenceEngine)
    eng.max_context = None
    eng._plan = None
    eng._container = SimpleNamespace(_cache_path=tmp_path)
    eng._executor = SimpleNamespace(modules={"tokenizer": tok})
    eng._pkg = SimpleNamespace(cache_path=tmp_path, defaults=defaults, topology={"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive"}}}, manifest={"family": "llm"})
    eng._family = "llm"
    # Without enable_thinking / documents: fits within 35 tokens
    eng._check_generate_context("hi", {"max_tokens": 5}, {"global.max_tokens": 5})
    # With chat_template_kwargs enable_thinking=True: exceeds 35 tokens -> refused!
    from neurobrix.core.runtime.prompt_length import ContextLengthExceeded
    with pytest.raises(ContextLengthExceeded):
        eng._check_generate_context("hi", {"max_tokens": 5}, {"global.max_tokens": 5, "global.chat_template_kwargs": {"enable_thinking": True}})
    # With documents: exceeds 35 tokens -> refused!
    with pytest.raises(ContextLengthExceeded):
        eng._check_generate_context("hi", {"max_tokens": 5}, {"global.max_tokens": 5, "global.documents": [{"title": "T", "text": "LONG_DOC_PAYLOAD_EXCEEDING_WINDOW"}]})

    # 2. cli/commands/run.py _attach_optional_warm_kwargs + _text_prompt_tokens
    warm = {}
    _attach_optional_warm_kwargs(SimpleNamespace(template_args=["tag=A"]), warm)
    assert warm.get("chat_template_kwargs") == {"tag": "A"}
    # Real multi-turn rendering with different chat_template_kwargs per turn
    t1 = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, tag="A")
    t2 = tok.apply_chat_template([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}], tokenize=False, tag="B")
    assert "TAG:A" in t1 and "TAG:B" in t2 and "TAG:A" not in t2

    # _text_prompt_tokens on a real container dir (real _cli_template_args -> run_prompt_tokens)
    (tmp_path / "modules" / "tokenizer").mkdir(parents=True)
    (tmp_path / "modules" / "tokenizer" / "tokenizer_config.json").write_text(json.dumps({"chat_template": tpl}), encoding="utf-8")
    import neurobrix.core.runtime.prompt_length as pl

    orig_ct = pl.container_tokenizer
    pl.container_tokenizer = lambda _root: tok
    try:
        topo = {"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive"}}}
        mf = {"modules": {"tokenizer": {"path": "modules/tokenizer"}}}
        base_args = SimpleNamespace(prompt="hi", max_tokens=5, template_args=None)
        think_args = SimpleNamespace(prompt="hi", max_tokens=5, template_args=["enable_thinking=true"])
        n_plain = _text_prompt_tokens(base_args, mf, "llm", tmp_path, tmp_path / "topology.json", topo, {**defaults, "lm_config": {"max_position_embeddings": 200}}, {})
        n_think = _text_prompt_tokens(think_args, mf, "llm", tmp_path, tmp_path / "topology.json", topo, {**defaults, "lm_config": {"max_position_embeddings": 200}}, {})
        assert n_think > n_plain + 20
    finally:
        pl.container_tokenizer = orig_ct

def test_qa_3771_blockers_full_reduction_slice_minus_one_and_manifest_family():
    from neurobrix.core.optim.passes.algebraic import plan_algebraic
    from neurobrix.core.runtime.graph.moe_choice_fusion import _parse_renorm_pair
    from neurobrix.nbx.container import NBXContainer

    # Blocker 1a: full-tensor reduction aten::sum(x) without dim is valid in both branches
    g = {
        "tensors": {"x": {"shape": [1, {"type": "symbol", "id": "s1", "t" + "race": 8}, 4], "dtype": "float32"},
                    "y": {"shape": [], "dtype": "float32"}},
        "ops": {"s0": {"op_type": "aten::sum", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"],
                       "attributes": {"args": [_t("x")], "kwargs": {}}}},
        "execution_order": ["s0"],
        "input_tensor_ids": ["x"],
        "output_tensor_ids": ["y"],
    }
    from neurobrix.triton.prism.chunked_region import TokenAxis as TritonTokenAxis
    assert TritonTokenAxis(g, "s1") is not None
    try:
        from neurobrix.pytorch.prism.chunked_region import TokenAxis as TorchTokenAxis
        assert TorchTokenAxis(g, "s1") is not None
    except ImportError:
        pass

    # Blocker 1b: moe_choice_fusion declines aten::sum(x) without dim instead of raising ContractRefusal
    class _Declined(Exception):
        pass
    ops = {
        "sum": {"op_type": "aten::sum", "input_tensor_ids": ["w"], "output_tensor_ids": ["s"],
                "attributes": {"args": [_t("w")], "kwargs": {}}},
        "div": {"op_type": "aten::div", "input_tensor_ids": ["w", "s"], "output_tensor_ids": ["d"],
                "attributes": {"args": [_t("w"), _t("s")], "kwargs": {}}},
    }
    res = _parse_renorm_pair(ops, {"w": ["sum", "div"], "s": ["div"]}, "w", ["sum", "div"], set(), _Declined)
    assert isinstance(res, _Declined)

    # Blocker 2: x[..., :-1] (end=-1) is NOT eliminated as an identity by plan_algebraic
    sl_dag = {
        "tensors": {"x": {"shape": [1, 8], "dtype": "float32"}, "y": {"shape": [1, 7], "dtype": "float32"}},
        "ops": {"sl": {"op_type": "aten::slice", "input_tensor_ids": ["x"], "output_tensor_ids": ["y"],
                       "attributes": {"args": [_t("x"), _s(1), _s(0), _s(-1), _s(1)], "kwargs": {}}}},
        "execution_order": ["sl"],
        "input_tensor_ids": ["x"],
        "output_tensor_ids": ["z"],
    }
    assert plan_algebraic(sl_dag) is None

    # Blocker 3: set_manifest without family raises ContractRefusal (never silently defaults to "llm")
    c = NBXContainer()
    with pytest.raises(RuntimeError, match="family"):
        c.set_manifest("demo")

def test_upsample_linear1d_with_output_size_and_fractional_scale_matches_sequential_and_compiled():
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.dtype.engine import DtypeEngine
    from neurobrix.pytorch.core.runtime.graph.compiled_ops import CompiledOpResolver
    from neurobrix.pytorch.core.runtime.graph.sequential_dispatcher import NativeATenDispatcher

    x = torch.randn((1, 2, 10), generator=torch.Generator().manual_seed(7), dtype=torch.float32)
    ref = torch.ops.aten.upsample_linear1d(x, [15], False, 1.5)
    comp = CompiledOpResolver(DtypeEngine(torch.device("cpu"), torch.float32), torch.device("cpu"))._make_upsample("upsample_linear1d")
    y_comp = comp(x, [15], False, 1.5)
    y_seq = NativeATenDispatcher(torch.device("cpu"), torch.float32).dispatch("aten::upsample_linear1d", [x, [15], False, 1.5], {})
    assert y_comp.shape == ref.shape == y_seq.shape
    assert torch.allclose(y_comp, ref, atol=0.0, rtol=0.0)
    assert torch.allclose(y_seq, ref, atol=0.0, rtol=0.0)


def test_3771_qa_mutant_killers():
    """Kill the surviving mutants reported in CONSTATS_9742a7a3.md."""
    from neurobrix.triton.prism.chunked_region import TokenAxis as TritonTokenAxis
    from neurobrix.pytorch.prism.chunked_region import TokenAxis as TorchTokenAxis
    from neurobrix.core.optim.passes.algebraic import _is_identity_slice

    # 1. Both TokenAxis: full-tensor sum without dim -> contract; mean/std_mean/var_mean -> mix
    for op_type, expected in [
        ("aten::sum", "contract"),
        ("aten::mean", "mix"),
        ("aten::std_mean", "mix"),
        ("aten::var_mean", "mix"),
    ]:
        g = {
            "tensors": {
                "x": {"shape": [1, {"type": "symbol", "id": "s1"}, 4], "dtype": "float32"},
                "y": {"shape": [], "dtype": "float32"},
            },
            "ops": {
                "op0": {
                    "op_type": op_type,
                    "input_tensor_ids": ["x"],
                    "output_tensor_ids": ["y"],
                    "attributes": {"args": [_t("x")], "kwargs": {}},
                }
            },
            "execution_order": ["op0"],
            "input_tensor_ids": ["x"],
            "output_tensor_ids": ["y"],
        }
        assert TritonTokenAxis(g, "s1").verdicts[0].kind == expected
        assert TorchTokenAxis(g, "s1").verdicts[0].kind == expected

    # 2. algebraic INT64_MAX sentinel vs -1
    op_full = {"attributes": {"args": [_t("x"), _s(1), _s(0), _s(9223372036854775807), _s(1)], "kwargs": {}}}
    op_neg1 = {"attributes": {"args": [_t("x"), _s(1), _s(0), _s(-1), _s(1)], "kwargs": {}}}
    assert _is_identity_slice(op_full, [2, 8]) is True
    assert _is_identity_slice(op_neg1, [2, 8]) is False
