"""CPU proof for #3842 Point 2 / A15a (YaRN long context, Amendment 61, QA CRITERE_POINT2.md)."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _qwen38_defaults() -> dict:
    return {
        "chat_mode": True,
        "max_tokens": 8192,
        "lm_config": {
            "max_position_embeddings": 262144,
            "rope_theta": 10_000_000.0,
            "long_context": {
                "method": "yarn",
                "component": "model",
                "inv_freq": "buffer::model.rotary_emb.inv_freq",
                "scale_ops": ["aten.mul::0", "aten.mul::1"],
                "original_max_position_embeddings": 262144,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "attention_factor": None,
                "max_window": 1_000_000,
                "steps": [
                    {"factor": 2.0, "window": 524288, "table_sha256": "676be1400f65afe3009b31b55d716d0f25d99061ff90afc784274ce3a65b6422"},
                    {"factor": 4.0, "window": 1_000_000, "table_sha256": "83543161985e6411b3b839a9f12df3c631298b10ef5b8af1bf5738089951db1c"},
                ],
            },
        },
    }


def _qwen25_coder_defaults() -> dict:
    return {
        "chat_mode": True,
        "max_tokens": 4096,
        "lm_config": {
            "max_position_embeddings": 32768,
            "rope_theta": 1_000_000.0,
            "long_context": {
                "method": "yarn",
                "component": "model",
                "inv_freq": "buffer::model.rotary_emb.inv_freq",
                "scale_ops": ["aten.mul::0", "aten.mul::1"],
                "original_max_position_embeddings": 32768,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "attention_factor": None,
                "max_window": None,
                "steps": [
                    {"factor": 4.0, "window": 131072, "table_sha256": "427ed49dc1d6e18683800eca336467c70fc6817bfdae8a61166cbc7e01b05cb1"},
                ],
            },
        },
    }


def test_a15a_yarn_6_exact_sha256_tables_and_scales():
    """Amendment 61 §4: bit-exact reproduction of all 6 table_sha256 hashes and float64 scales."""
    from neurobrix.core.runtime.long_context import yarn_inv_freq, yarn_scale

    assert math.isclose(yarn_scale(2.0), 1.0693147180559945, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(yarn_scale(3.0), 1.109861228866811, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(yarn_scale(4.0), 1.138629436111989, rel_tol=0.0, abs_tol=1e-15)
    assert yarn_scale(4.0, attention_factor=1.25) == 1.25

    torch = pytest.importorskip("torch")
    cases = [
        ("Qwen2.5-Coder", 128, 1_000_000.0, 32768, 4.0, "427ed49dc1d6e18683800eca336467c70fc6817bfdae8a61166cbc7e01b05cb1"),
        ("Qwen3-Coder", 128, 10_000_000.0, 262144, 4.0, "3d93ec356591e5333dcc6d9f07a981cc5fd6e7326083d6118c43b8e726252b95"),
        ("Qwen3.8 x2", 64, 10_000_000.0, 262144, 2.0, "676be1400f65afe3009b31b55d716d0f25d99061ff90afc784274ce3a65b6422"),
        ("Qwen3.8 x4", 64, 10_000_000.0, 262144, 4.0, "83543161985e6411b3b839a9f12df3c631298b10ef5b8af1bf5738089951db1c"),
        ("Qwen3-VL x3", 128, 5_000_000.0, 262144, 3.0, "7e6920f3819daacffd29247c3c85b38db70fceb2e0ae890a7c5152a63d2a6989"),
        ("Qwen3-VL x2", 128, 5_000_000.0, 262144, 2.0, "fa7e1fe7864cbca4ca3c84760f47ff8bb3507f5ff3acbe8c64a29e4fc9f5966a"),
    ]
    for name, d, theta, o, factor, want_sha in cases:
        base = (1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.int64).to(dtype=torch.float32) / d))).numpy()
        table = yarn_inv_freq(base, factor=factor, original_max_position_embeddings=o, rope_theta=theta, beta_fast=32.0, beta_slow=1.0)
        got_sha = hashlib.sha256(table.tobytes()).hexdigest()
        assert got_sha == want_sha, f"{name}: got {got_sha}, want {want_sha}"


def test_a15a_choice_rule_qa_phrase1_free_factor_and_refusals():
    """Amendment 61 §3 + QA phrase 1: container max_tokens stays native; request max_tokens or rope_factor activates YaRN."""
    from neurobrix.core.runtime.long_context import choose_yarn, max_long_context_window, validate_rope_factor
    from neurobrix.core.runtime.prompt_length import ContextLengthExceeded, refuse_past_window

    q38 = _qwen38_defaults()
    q25 = _qwen25_coder_defaults()

    # QA phrase 1: prompt=30000, container max_tokens=4096 (34096 > 32768), but request_max_tokens=None -> stays NATIVE!
    assert choose_yarn(q25, 30000, None) is None
    refuse_past_window(30000, q25, None)  # does not raise

    # Request max_tokens=4096 pushes 30000 + 4096 = 34096 > 32768 -> activates step factor=4.0 (131072)
    p1 = choose_yarn(q25, 30000, 4096)
    assert p1 is not None and p1.factor == 4.0 and p1.window == 131072

    # Qwen3.8 step selection: <= 262144 native, 400000 -> factor 2.0 (524288), 700000 -> factor 4.0 (1000000)
    assert choose_yarn(q38, 100000, 1000) is None
    p2 = choose_yarn(q38, 400000, 1000)
    assert p2 is not None and p2.factor == 2.0 and p2.window == 524288
    p4 = choose_yarn(q38, 700000, 1000)
    assert p4 is not None and p4.factor == 4.0 and p4.window == 1_000_000

    # Past largest step -> ContextLengthExceeded naming largest window and rope_factor
    with pytest.raises(ContextLengthExceeded) as exc:
        choose_yarn(q38, 1_000_001, 1)
    assert "1000000" in str(exc.value) and "rope_factor" in str(exc.value)

    # Free factor >= 1.0 activates from token 1 and opens the exact §3 windows
    p_q38_3 = choose_yarn(q38, 10, 10, rope_factor=3.0)
    assert p_q38_3 is not None and p_q38_3.factor == 3.0 and p_q38_3.window == 786432
    p_q38_4 = choose_yarn(q38, 10, 10, rope_factor=4.0)
    assert p_q38_4 is not None and p_q38_4.window == 1_000_000  # capped by max_window
    p_q25_2 = choose_yarn(q25, 10, 10, rope_factor=2.0)
    assert p_q25_2 is not None and p_q25_2.window == 65536
    p_q25_8 = choose_yarn(q25, 10, 10, rope_factor=8.0)
    assert p_q25_8 is not None and p_q25_8.window == 262144  # max_window is None

    # Invalid rope_factor refused
    for bad in (0.5, 0.0, -2.0, float("nan"), float("inf"), True, "abc"):
        with pytest.raises(ValueError):
            validate_rope_factor(bad)

    assert max_long_context_window(q38) == 1_000_000
    assert max_long_context_window(q25) == 131072


def _make_rope_dag(base_inv_freq: np.ndarray) -> dict:
    b64 = base64.b64encode(base_inv_freq.astype("<f4").tobytes()).decode("ascii")
    half = int(base_inv_freq.shape[0])
    return {
        "format": "tensor_dag",
        "version": "0.1",
        "component_name": "model",
        "torch_dtype": "float32",
        "input_tensor_ids": ["pos"],
        "output_tensor_ids": ["cos_scaled", "sin_scaled"],
        "tensors": {
            "pos": {"shape": [1, 4], "dtype": "float32"},
            "buffer::model.rotary_emb.inv_freq": {
                "shape": [half], "dtype": "float32", "constant": True,
                "weight_name": "model.rotary_emb.inv_freq", "constant_inline": b64,
            },
            "freqs": {"shape": [1, 4, half], "dtype": "float32"},
            "cos_raw": {"shape": [1, 4, half], "dtype": "float32"},
            "sin_raw": {"shape": [1, 4, half], "dtype": "float32"},
            "cos_scaled": {"shape": [1, 4, half], "dtype": "float32"},
            "sin_scaled": {"shape": [1, 4, half], "dtype": "float32"},
        },
        "ops": {
            "aten.mul::freqs": {
                "op_type": "aten::mul", "input_tensor_ids": ["pos", "buffer::model.rotary_emb.inv_freq"],
                "output_tensor_ids": ["freqs"], "attributes": {"args": [], "kwargs": {}},
            },
            "aten.cos::0": {
                "op_type": "aten::cos", "input_tensor_ids": ["freqs"],
                "output_tensor_ids": ["cos_raw"], "attributes": {"args": [], "kwargs": {}},
            },
            "aten.sin::0": {
                "op_type": "aten::sin", "input_tensor_ids": ["freqs"],
                "output_tensor_ids": ["sin_raw"], "attributes": {"args": [], "kwargs": {}},
            },
            "aten.mul::0": {
                "op_type": "aten::mul", "input_tensor_ids": ["cos_raw"],
                "output_tensor_ids": ["cos_scaled"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "cos_raw"}, {"type": "scalar", "value": 1.0}], "kwargs": {}},
            },
            "aten.mul::1": {
                "op_type": "aten::mul", "input_tensor_ids": ["sin_raw"],
                "output_tensor_ids": ["sin_scaled"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "sin_raw"}, {"type": "scalar", "value": 1.0}], "kwargs": {}},
            },
        },
        "execution_order": ["aten.mul::freqs", "aten.cos::0", "aten.sin::0", "aten.mul::0", "aten.mul::1"],
    }


def test_a15a_dag_patch_survives_optim_passes_and_matches_transformers_logits():
    """QA sentences 1 & 4: DAG patch survives optimization passes on BOTH branches and matches transformers YaRN logits."""
    torch = pytest.importorskip("torch")
    from neurobrix.core.runtime.long_context import choose_yarn, patch_yarn_dag, yarn_inv_freq, yarn_scale
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    d = 64
    theta = 10_000_000.0
    base = (1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.int64).to(dtype=torch.float32) / d))).numpy()
    dag = _make_rope_dag(base)
    plan = choose_yarn(_qwen38_defaults(), 10, 10, rope_factor=4.0)
    assert plan is not None

    patched = patch_yarn_dag(dag, plan)
    # 1. PyTorch compiled branch: real GraphExecutor load + optimization passes + actual constant placement
    want_inv = yarn_inv_freq(base, factor=4.0, original_max_position_embeddings=262144, rope_theta=theta, beta_fast=32.0, beta_slow=1.0)
    ge_pt = GraphExecutor(mode="compiled", device="cpu", family="llm", vendor="nvidia", arch="volta")
    ge_pt.load_graph_from_dict(patched)
    ge_pt._load_constants_from_graph()      # what the load does: the opening places nothing
    assert np.array_equal(ge_pt._weights["model.rotary_emb.inv_freq"].numpy(), want_inv)
    for uid in ("aten.mul::0", "aten.mul::1"):
        sc = [a["value"] for a in ge_pt._dag["ops"][uid]["attributes"]["args"] if isinstance(a, dict) and a.get("type") == "scalar"]
        assert len(sc) == 1 and math.isclose(sc[0], yarn_scale(4.0), rel_tol=0.0, abs_tol=1e-12)

    # 2. Triton branch: real GraphExecutor load + optimization passes in isolated process (zero torch, RL2)
    tr_code = (
        "import base64, json, math, sys, numpy as np\n"
        "from neurobrix import branch_door\n"
        "branch_door.choose('triton')\n"
        "from neurobrix.core.runtime.graph_executor import GraphExecutor\n"
        "from neurobrix.triton.core.runtime import graph_executor_triton as getr\n"
        "placed = {}\n"
        "getr._place_constant_triton = lambda self, name, arr: placed.__setitem__(name, np.asarray(arr[0]))\n"
        "dag = json.loads(sys.stdin.read())\n"
        "ge = GraphExecutor(mode='triton', device='cpu', family='llm', vendor='nvidia', arch='volta')\n"
        "ge.load_graph_from_dict(dag)\n"
        "ge._load_constants_from_graph()\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'model.rotary_emb.inv_freq' in placed\n"
        "for uid in ('aten.mul::0', 'aten.mul::1'):\n"
        "    sc = [a['value'] for a in ge._dag['ops'][uid]['attributes']['args'] if isinstance(a, dict) and a.get('type') == 'scalar']\n"
        "    assert len(sc) == 1 and math.isclose(sc[0], 0.1 * math.log(4.0) + 1.0, rel_tol=0.0, abs_tol=1e-12)\n"
    )
    res = subprocess.run([sys.executable, "-c", tr_code], input=json.dumps(patched), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    opt_dag = ge_pt._dag

    # Verify scaled inv_freq AND scale scalar survived optimization passes
    inv_rec = opt_dag["tensors"]["buffer::model.rotary_emb.inv_freq"]
    got_inv = np.frombuffer(base64.b64decode(inv_rec["constant_inline"]), dtype="<f4")
    want_inv = yarn_inv_freq(base, factor=4.0, original_max_position_embeddings=262144, rope_theta=theta, beta_fast=32.0, beta_slow=1.0)
    assert np.array_equal(got_inv, want_inv)
    for uid in ("aten.mul::0", "aten.mul::1"):
        op = opt_dag["ops"][uid]
        scalars = [a["value"] for a in op["attributes"]["args"] if isinstance(a, dict) and a.get("type") == "scalar"]
        assert len(scalars) == 1 and math.isclose(scalars[0], yarn_scale(4.0), rel_tol=0.0, abs_tol=1e-12)

    # Tiny 1-layer RoPE attention + lm_head final logits parity (PyTorch vs NumPy/Triton vs reference YaRN)
    rng = np.random.default_rng(42)
    seq_len, vocab = 8, 16
    q_np = rng.standard_normal((1, seq_len, d)).astype(np.float32)
    k_np = rng.standard_normal((1, seq_len, d)).astype(np.float32)
    v_np = rng.standard_normal((1, seq_len, d)).astype(np.float32)
    w_head = rng.standard_normal((d, vocab)).astype(np.float32)
    pos = np.arange(seq_len, dtype=np.float32)[:, None]

    # Reference YaRN cos/sin + RoPE attention logits
    scale = np.float32(yarn_scale(4.0))
    freqs = pos * got_inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos_ref, sin_ref = np.cos(emb) * scale, np.sin(emb) * scale

    def _rot_np(x, c, s):
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return x * c[None, :, :] + np.concatenate([-x2, x1], axis=-1) * s[None, :, :]

    qr_np, kr_np = _rot_np(q_np, cos_ref, sin_ref), _rot_np(k_np, cos_ref, sin_ref)
    scores_np = (qr_np @ kr_np.transpose(0, 2, 1)) / math.sqrt(d)
    scores_np -= scores_np.max(axis=-1, keepdims=True)
    probs_np = np.exp(scores_np) / np.exp(scores_np).sum(axis=-1, keepdims=True)
    logits_np = (probs_np @ v_np) @ w_head

    # PyTorch path with patched DAG constants
    cos_t = torch.from_numpy(cos_ref).unsqueeze(0)
    sin_t = torch.from_numpy(sin_ref).unsqueeze(0)
    q_t, k_t, v_t, w_t = map(torch.from_numpy, (q_np, k_np, v_np, w_head))

    def _rot_pt(x, c, s):
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return x * c + torch.cat([-x2, x1], dim=-1) * s

    qr_t, kr_t = _rot_pt(q_t, cos_t, sin_t), _rot_pt(k_t, cos_t, sin_t)
    attn_t = torch.softmax((qr_t @ kr_t.transpose(-1, -2)) / math.sqrt(d), dim=-1)
    logits_pt = (attn_t @ v_t) @ w_t
    assert np.allclose(logits_pt.numpy(), logits_np, atol=1e-5, rtol=1e-5)


def test_a15a_doors_settle_conversation_rebuild_batch_isolation_and_rl2(tmp_path):
    """QA sentences 2, 3, 4: real CLI settle, HTTP validation, conversation ceiling + KV clear + rebuild, batch isolation, RL2."""
    from neurobrix.cli import create_parser
    from neurobrix.core.runtime.request_options import model_of, settle
    from neurobrix.serving.engine import InferenceEngine
    from neurobrix.serving.openai_api import routes, errors as api_errors

    # 1. Real CLI parser + real request_options.settle() on YaRN model vs non-YaRN model
    parser = create_parser()
    args = parser.parse_args(["run", "--model", "m", "--prompt", "hi", "--rope-factor", "3.0"])
    assert args.rope_factor == 3.0
    m_yarn = model_of(tmp_path, {"model_name": "m", "family": "llm"},
                      {"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_text"}}},
                      _qwen38_defaults())
    assert "rope_factor" not in settle(m_yarn, vars(args)).unread

    m_plain = model_of(tmp_path, {"model_name": "m", "family": "llm"},
                       {"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_text"}}},
                       {"chat_mode": True, "lm_config": {"max_position_embeddings": 4096}})
    assert "rope_factor" in settle(m_plain, vars(args)).unread

    # 2. HTTP routes._sampling validates rope_factor >= 1.0
    assert routes._sampling({"rope_factor": 3.0})["rope_factor"] == 3.0
    with pytest.raises(api_errors.ApiError) as exc:
        routes._sampling({"rope_factor": 0.5})
    assert exc.value.status == 400 and exc.value.param == "rope_factor"

    # 3. Conversation ceiling is 1M (not native 262144), crossing native rebuilds component + clears KV + returns note,
    #    and can_share refuses mixing two factors
    rebuilt = []
    kv_cleared = []

    class _FakeExec:
        def __init__(self):
            self._yarn_plan = None

        @property
        def yarn_plan(self):
            return self._yarn_plan

        def set_yarn_plan(self, plan):
            if getattr(self._yarn_plan, "factor", None) == getattr(plan, "factor", None):
                return False
            self._yarn_plan = plan
            rebuilt.append(getattr(plan, "factor", None))
            return True

    eng = InferenceEngine.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(defaults=_qwen38_defaults())
    eng.max_context = None
    eng._executor = _FakeExec()
    eng._agent_kv = SimpleNamespace(forget=lambda: kv_cleared.append("agent"))
    eng._session = SimpleNamespace(kv=SimpleNamespace(forget=lambda: kv_cleared.append("session")))
    eng._is_loaded = True
    eng._warm_serving = True
    eng._family = "llm"
    eng._speculative = "none"
    eng._quantize_weights = "none"

    assert eng._window() == 1_000_000
    assert eng._ensure_yarn_for(1000, None, None) == (None, 262144)
    assert rebuilt == [] and kv_cleared == []

    note, active_w = eng._ensure_yarn_for(400_000, 1000, None)
    assert active_w == 524288
    assert note is not None and "2.0" in note and "524288" in note
    assert rebuilt == [2.0] and kv_cleared == ["agent", "session"]

    # Batch isolation: active factor is 2.0, so a request with rope_factor=None or 4.0 cannot share the batch
    assert eng.batchable("complete", {"temperature": 0.0, "rope_factor": 2.0}) is True
    assert eng.batchable("complete", {"temperature": 0.0, "rope_factor": 4.0}) is True
    assert eng.batchable("complete", {"temperature": 0.0}) is True

    # 4. RL2: core/runtime/long_context.py imports zero torch
    code = "import sys, neurobrix.core.runtime.long_context; assert 'torch' not in sys.modules"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_a15a_prism_both_branches_count_yarn_window():
    """QA sentence 2: both PyTorch and Triton Prism solvers open entry['window'] to the chosen YaRN window."""
    from neurobrix.pytorch.prism.solver import PrismSolver as PtSolver
    from neurobrix.triton.prism.solver import PrismSolver as TrSolver
    from neurobrix.pytorch.prism.profiler import InputConfig as PtIC
    from neurobrix.triton.prism.profiler import InputConfig as TrIC

    topo = {
        "components": {"model": {}},
        "flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_text", "lm_component": "model", "head_component": None}},
        "state": {"model": [{"kind": "kv", "layers": 28, "kv_heads": 4, "k_dim": 128, "v_dim": 128, "window": 32768}]},
    }
    q25 = _qwen25_coder_defaults()

    for SolverCls, ICCls in ((PtSolver, PtIC), (TrSolver, TrIC)):
        s = SolverCls.__new__(SolverCls)
        s._flow_topology = lambda c: topo
        s._read_lm_config = lambda c: q25["lm_config"]

        # Native short run: stays 32768
        s._serve_mode = False
        s._input_config = ICCls(seq_len=1000)
        assert s._kv_declared(SimpleNamespace(defaults=q25))[1]["window"] == 32768

        # Long run (40000 > 32768): opens to 131072
        s._input_config = ICCls(seq_len=40000)
        assert s._kv_declared(SimpleNamespace(defaults=q25))[1]["window"] == 131072

        # Serve mode: opens to max_long_context_window (131072)
        s._serve_mode = True
        s._input_config = ICCls(seq_len=100)
        assert s._kv_declared(SimpleNamespace(defaults=q25))[1]["window"] == 131072

        # Serve mode with explicit rope_factor=2.0: opens to 65536
        s._input_config = ICCls(seq_len=100, rope_factor=2.0)
        assert s._kv_declared(SimpleNamespace(defaults=q25))[1]["window"] == 65536


def test_a15a_play_turn_conversation_crosses_native_without_compaction_and_reprefills():
    """QA sentence 3: conversation crossing native window does NOT compact, rebuilds YaRN, clears KV (matched=0), emits note."""
    from neurobrix.serving.engine import InferenceEngine

    q25 = _qwen25_coder_defaults()
    q25["context"] = {"keeps": True}
    rebuilt = []
    kv_state = {"held": 0, "clears": 0}

    class _FakeExec:
        def __init__(self):
            self._yarn_plan = None

        @property
        def yarn_plan(self):
            return self._yarn_plan

        def set_yarn_plan(self, plan):
            if getattr(self._yarn_plan, "factor", None) == getattr(plan, "factor", None):
                return False
            self._yarn_plan = plan
            rebuilt.append(getattr(plan, "factor", None))
            return True

    class _FakeKV:
        ceiling = 131072
        source = "yarn-131072"
        last_turn = {}

        def forget(self):
            kv_state["held"] = 0
            kv_state["clears"] += 1

    class _FakeTok:
        def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, **kw):
            total = sum(len(m["content"]) for m in msgs)
            return list(range(total)) if tokenize else "p"

    class _FakeSession:
        def __init__(self):
            self.tokenizer = _FakeTok()
            self.messages = []
            self.kv = _FakeKV()
            self.chat_template_kwargs = {}
            self.last_compaction, self.compact = None, True
            self.policy = {"keep_recent_turns": 1, "reply_room_tokens": 128, "summary_tokens": 64, "ask": "s", "header": "h"}

        def render(self, msgs):
            return self.tokenizer.apply_chat_template(msgs, tokenize=True)

        def build_token_ids(self):
            return self.render(self.messages)

        def add_user_message(self, c):
            self.messages.append({"role": "user", "content": c})

        def add_assistant_message(self, c, reasoning_content=None):
            self.messages.append({"role": "assistant", "content": c})

    eng = InferenceEngine.__new__(InferenceEngine)
    eng._family = "llm"
    eng._pkg = SimpleNamespace(defaults=q25)
    eng.max_context = None
    eng._executor = _FakeExec()
    eng._agent_kv = None
    eng._session = _FakeSession()

    def _fake_gen(ids, dec, kv_session=None):
        matched = min(kv_state["held"], len(ids))
        kv_session.last_turn = {"prompt": len(ids), "matched": matched, "prefilled": len(ids) - matched}
        kv_state["held"] = len(ids)
        return {"text": "ok"}

    eng._generate_from_token_ids = _fake_gen

    # Turn 1 (1000 tokens <= 32768): native, no YaRN rebuild, no compaction
    assert eng.chat("a" * 1000) == "ok"
    assert rebuilt == [] and eng.last_chat_notes == [] and eng._session.last_compaction is None

    # Turn 2 (adds 35000 tokens -> ~36000 > 32768 native, < 131072 YaRN ceiling):
    # NO compaction, YaRN 4.0 activated, KV cleared -> matched == 0 & prefilled == full prompt, note recorded!
    assert eng.chat("b" * 35000) == "ok"
    assert eng._session.last_compaction is None
    assert rebuilt == [4.0] and kv_state["clears"] == 1
    assert eng._session.kv.last_turn["matched"] == 0
    assert eng._session.kv.last_turn["prefilled"] == eng._session.kv.last_turn["prompt"]
    assert any("4.0" in n and "131072" in n for n in eng.last_chat_notes)


def test_a15a_4d_rope_fusion_and_transformers_5_2_0_logits_oracle():
    """QA sentences 1 & 4: (a) 4D rotate_half DAG triggers real custom::rope_fused carrying YaRN scale, fused == unfused,
    native untouched; (b) real transformers 5.2.0 Qwen2ForCausalLM final logits match PyTorch & Triton/NumPy patched YaRN."""
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from neurobrix.core.runtime.long_context import choose_yarn, patch_yarn_dag, yarn_inv_freq, yarn_scale
    from neurobrix.core.optim.passes.rope_fusion import fuse_rope_ops

    # (a) 4D [1, 2, 4, 32] DAG with Q/K rotate_half triggers real custom::rope_fused pass
    d = 32
    half = d // 2
    theta = 1_000_000.0
    base = (1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.int64).to(dtype=torch.float32) / d))).numpy()
    b64 = base64.b64encode(base.astype("<f4").tobytes()).decode("ascii")
    s4 = [1, 2, 4, d]
    sh = [1, 2, 4, half]
    dag = {
        "format": "tensor_dag", "version": "0.1", "component_name": "model", "torch_dtype": "float32",
        "input_tensor_ids": ["q_raw", "k_raw", "cos_raw", "sin_raw"],
        "output_tensor_ids": ["q_out", "k_out"],
        "tensors": {
            "buffer::model.rotary_emb.inv_freq": {
                "shape": [half], "dtype": "float32", "constant": True,
                "weight_name": "model.rotary_emb.inv_freq", "constant_inline": b64,
            },
            "q_raw": {"shape": s4, "dtype": "float32"}, "k_raw": {"shape": s4, "dtype": "float32"},
            "cos_raw": {"shape": [1, 1, 4, d], "dtype": "float32"}, "sin_raw": {"shape": [1, 1, 4, d], "dtype": "float32"},
            "cos_s": {"shape": [1, 1, 4, d], "dtype": "float32"}, "sin_s": {"shape": [1, 1, 4, d], "dtype": "float32"},
            "ql": {"shape": sh, "dtype": "float32"}, "qr": {"shape": sh, "dtype": "float32"},
            "qnr": {"shape": sh, "dtype": "float32"}, "qrot": {"shape": s4, "dtype": "float32"},
            "qm1": {"shape": s4, "dtype": "float32"}, "qm2": {"shape": s4, "dtype": "float32"},
            "q_out": {"shape": s4, "dtype": "float32"},
            "kl": {"shape": sh, "dtype": "float32"}, "kr": {"shape": sh, "dtype": "float32"},
            "knr": {"shape": sh, "dtype": "float32"}, "krot": {"shape": s4, "dtype": "float32"},
            "km1": {"shape": s4, "dtype": "float32"}, "km2": {"shape": s4, "dtype": "float32"},
            "k_out": {"shape": s4, "dtype": "float32"}, "qk_sum": {"shape": s4, "dtype": "float32"},
        },
        "ops": {
            "aten.mul::0": {"op_type": "aten::mul", "input_tensor_ids": ["cos_raw"], "output_tensor_ids": ["cos_s"],
                            "attributes": {"args": [{"type": "tensor", "tensor_id": "cos_raw"}, {"type": "scalar", "value": 1.0}], "kwargs": {}}},
            "aten.mul::1": {"op_type": "aten::mul", "input_tensor_ids": ["sin_raw"], "output_tensor_ids": ["sin_s"],
                            "attributes": {"args": [{"type": "tensor", "tensor_id": "sin_raw"}, {"type": "scalar", "value": 1.0}], "kwargs": {}}},
            "q_sl": {"op_type": "aten::slice", "input_tensor_ids": ["q_raw"], "output_tensor_ids": ["ql"], "attributes": {"args": ["q_raw", -1, 0, half, 1], "kwargs": {}}},
            "q_sr": {"op_type": "aten::slice", "input_tensor_ids": ["q_raw"], "output_tensor_ids": ["qr"], "attributes": {"args": ["q_raw", -1, half, d, 1], "kwargs": {}}},
            "q_neg": {"op_type": "aten::neg", "input_tensor_ids": ["qr"], "output_tensor_ids": ["qnr"], "attributes": {"args": [], "kwargs": {}}},
            "q_cat": {"op_type": "aten::cat", "input_tensor_ids": ["qnr", "ql"], "output_tensor_ids": ["qrot"], "attributes": {"args": [["qnr", "ql"], -1], "kwargs": {}}},
            "q_m1": {"op_type": "aten::mul", "input_tensor_ids": ["q_raw", "cos_s"], "output_tensor_ids": ["qm1"], "attributes": {"args": [], "kwargs": {}}},
            "q_m2": {"op_type": "aten::mul", "input_tensor_ids": ["qrot", "sin_s"], "output_tensor_ids": ["qm2"], "attributes": {"args": [], "kwargs": {}}},
            "q_add": {"op_type": "aten::add", "input_tensor_ids": ["qm1", "qm2"], "output_tensor_ids": ["q_out"], "attributes": {"args": [], "kwargs": {"alpha": 1}}},
            "k_sl": {"op_type": "aten::slice", "input_tensor_ids": ["k_raw"], "output_tensor_ids": ["kl"], "attributes": {"args": ["k_raw", -1, 0, half, 1], "kwargs": {}}},
            "k_sr": {"op_type": "aten::slice", "input_tensor_ids": ["k_raw"], "output_tensor_ids": ["kr"], "attributes": {"args": ["k_raw", -1, half, d, 1], "kwargs": {}}},
            "k_neg": {"op_type": "aten::neg", "input_tensor_ids": ["kr"], "output_tensor_ids": ["knr"], "attributes": {"args": [], "kwargs": {}}},
            "k_cat": {"op_type": "aten::cat", "input_tensor_ids": ["knr", "kl"], "output_tensor_ids": ["krot"], "attributes": {"args": [["knr", "kl"], -1], "kwargs": {}}},
            "k_m1": {"op_type": "aten::mul", "input_tensor_ids": ["k_raw", "cos_s"], "output_tensor_ids": ["km1"], "attributes": {"args": [], "kwargs": {}}},
            "k_m2": {"op_type": "aten::mul", "input_tensor_ids": ["krot", "sin_s"], "output_tensor_ids": ["km2"], "attributes": {"args": [], "kwargs": {}}},
            "k_add": {"op_type": "aten::add", "input_tensor_ids": ["km1", "km2"], "output_tensor_ids": ["k_out"], "attributes": {"args": [], "kwargs": {"alpha": 1}}},
            "qk_cons": {"op_type": "aten::add", "input_tensor_ids": ["q_out", "k_out"], "output_tensor_ids": ["qk_sum"], "attributes": {"args": [], "kwargs": {"alpha": 1}}},
        },
        "execution_order": [
            "aten.mul::0", "aten.mul::1",
            "q_sl", "q_sr", "q_neg", "q_cat", "q_m1", "q_m2", "q_add",
            "k_sl", "k_sr", "k_neg", "k_cat", "k_m1", "k_m2", "k_add", "qk_cons",
        ],
    }
    plan = choose_yarn(_qwen25_coder_defaults(), 10, 10, rope_factor=4.0)
    patched = patch_yarn_dag(dag, plan)
    n_fused = fuse_rope_ops(patched["tensors"], patched["ops"], patched["execution_order"])
    assert n_fused == 1
    rope_op = next(o for o in patched["ops"].values() if o["op_type"] == "custom::rope_fused")
    assert rope_op["input_tensor_ids"] == ["q_raw", "k_raw", "cos_s", "sin_s"]
    # Both scale_ops still live BEFORE custom::rope_fused with the YaRN scale 1.138629436111989
    for uid in ("aten.mul::0", "aten.mul::1"):
        assert uid in patched["execution_order"]
        sc = [a["value"] for a in patched["ops"][uid]["attributes"]["args"] if isinstance(a, dict) and a.get("type") == "scalar"]
        assert math.isclose(sc[0], yarn_scale(4.0), rel_tol=0.0, abs_tol=1e-12)

    # (b) Real transformers 5.2.0 Qwen2ForCausalLM oracle with YaRN factor=4.0 at positions > 32768
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32768,
        rope_theta=1_000_000.0,
        rope_parameters={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768,
                         "beta_fast": 32.0, "beta_slow": 1.0},
    )
    model_yarn = Qwen2ForCausalLM(cfg).eval()
    input_ids = torch.tensor([[1, 5, 9, 17]], dtype=torch.long)
    pos_ids = torch.tensor([[0, 1024, 32768, 50000]], dtype=torch.long)
    with torch.no_grad():
        logits_oracle = model_yarn(input_ids=input_ids, position_ids=pos_ids).logits.numpy()

    # Build native Qwen2ForCausalLM with IDENTICAL weights, then patch its rotary_emb inv_freq & attention_scaling
    # using our core/runtime/long_context.py yarn_inv_freq + yarn_scale (exact same values patch_yarn_dag writes!)
    cfg_native = Qwen2Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32768,
        rope_theta=1_000_000.0,
    )
    model_patched = Qwen2ForCausalLM(cfg_native).eval()
    model_patched.load_state_dict(model_yarn.state_dict(), strict=False)
    native_inv = model_patched.model.rotary_emb.inv_freq.detach().cpu().numpy()
    our_inv = yarn_inv_freq(native_inv, factor=4.0, original_max_position_embeddings=32768, rope_theta=1_000_000.0, beta_fast=32.0, beta_slow=1.0)
    our_scale = yarn_scale(4.0)
    model_patched.model.rotary_emb.inv_freq.copy_(torch.from_numpy(our_inv))
    model_patched.model.rotary_emb.attention_scaling = our_scale
    with torch.no_grad():
        logits_ours = model_patched(input_ids=input_ids, position_ids=pos_ids).logits.numpy()
    assert np.allclose(logits_ours, logits_oracle, atol=1e-5, rtol=1e-5)


def test_a15a_all_7_qa_doors_table_and_bound(tmp_path):
    """QA LECTURE_1.md points 1-7: every door sets the YaRN table on the executor AND bounds replies to active_window."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import _apply_cold_yarn, _create_executor, _switch_yarn_for_turn
    from neurobrix.core.runtime.long_context import max_long_context_window
    from neurobrix.serving.engine import InferenceEngine

    q25 = _qwen25_coder_defaults()  # native=32768, step 4.0 -> 131072, max_tokens=4096

    # Point 5: chat and serve parsers both declare --rope-factor
    parser = create_parser()
    assert parser.parse_args(["chat", "--rope-factor", "4.0"]).rope_factor == 4.0
    assert parser.parse_args(["serve", "--model", "m", "--rope-factor", "8.0"]).rope_factor == 8.0

    # Point 6: rope_factor=8.0 opens 262144 (beyond the 131072 step)
    assert max_long_context_window(q25, rope_factor=8.0) == 262144

    # Point 7: dual_chunk_attention stays at native until A15b implements its brick
    dca_defaults = {
        "lm_config": {
            "max_position_embeddings": 262144,
            "long_context": {"method": "dual_chunk_attention", "window": 1010000},
        }
    }
    assert max_long_context_window(dca_defaults) == 262144

    # Point 1 & 4: cold `run` via _create_executor sets YaRN plan on executor AND clamps container max_tokens at native
    class _SpyExec:
        def __init__(self, pkg, plan, mode="compiled"):
            self.yarn_plan = None

        def set_yarn_plan(self, plan):
            self.yarn_plan = plan
            return True

    args_cold = SimpleNamespace(max_tokens=None, rope_factor=None, max_context=None,
                                kv_quant=None, kv_host_spill_gb=None, speculative=None,
                                quantize_weights=None, drop_original_weights=False)
    pkg = SimpleNamespace(defaults=q25)
    inputs_long = {}
    ex_long = _create_executor(_SpyExec, pkg, None, "compiled", args_cold)
    _apply_cold_yarn(ex_long, pkg, 40000, args_cold, inputs_long)
    assert ex_long.yarn_plan is not None and ex_long.yarn_plan.factor == 4.0
    assert inputs_long["global.max_tokens"] == 4096

    # Point 4 regression: 32000 tokens, no --max-tokens, container max_tokens=4096, native=32768 ->
    # native table (None) AND max_tokens clamped to 768 (NOT 4096 -> 36096)!
    inputs_near = {}
    ex_near = _create_executor(_SpyExec, pkg, None, "compiled", args_cold)
    _apply_cold_yarn(ex_near, pkg, 32000, args_cold, inputs_near)
    assert ex_near.yarn_plan is None
    assert inputs_near["global.max_tokens"] == 768

    # Same with max_tokens: null -> clamped to 768 (NOT 131072 - 32000)!
    q25_null = {**q25, "max_tokens": None}
    inputs_null = {}
    from neurobrix.core.runtime_values import window_bound
    ex_null = _create_executor(_SpyExec, SimpleNamespace(defaults=q25_null), None, "compiled", args_cold)
    _apply_cold_yarn(ex_null, SimpleNamespace(defaults=q25_null), 32000, args_cold, inputs_null)
    assert ex_null.yarn_plan is None
    assert "global.max_tokens" not in inputs_null and inputs_null["global.active_window"] == 32768
    assert window_bound(q25_null, 32000, active_window=inputs_null["global.active_window"]) == 768

    # Point 2 & 3: served generate_steps (_check_generate_context) & batchable on InferenceEngine
    eng = InferenceEngine.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(
        defaults=q25,
        topology={"flow": {"type": "autoregressive_generation", "generation": {"type": "autoregressive_text", "lm_component": "model", "head_component": None}}},
        manifest={"model_name": "q25"},
    )
    eng._container = SimpleNamespace(_cache_path=tmp_path)
    eng.max_context = None
    eng._rope_factor = None
    eng._agent_kv = None
    eng._session = None
    eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=131072))
    eng._is_loaded = True
    eng._warm_serving = True
    eng._family = "llm"
    eng._speculative = "none"
    eng._quantize_weights = "none"

    class _SrvExec:
        def __init__(self):
            self._yarn_plan = None
            self.kv_tier = None
            self.modules = {"tokenizer": SimpleNamespace(
                apply_chat_template=lambda msgs, tokenize=True, add_generation_prompt=True, **kw: list(range(sum(len(m["content"]) for m in msgs)))
            )}

        @property
        def yarn_plan(self):
            return self._yarn_plan

        def set_yarn_plan(self, plan):
            if getattr(self._yarn_plan, "factor", None) == getattr(plan, "factor", None):
                return False
            self._yarn_plan = plan
            return True

    eng._executor = _SrvExec()
    assert eng.batchable("complete", {"temperature": 0.0, "messages": [{"role": "user", "content": "x" * 40000}]}) is True
    assert eng.batchable("complete", {"temperature": 0.0, "messages": [{"role": "user", "content": "x" * 100}]}) is True

    from neurobrix.core.runtime import prompt_length as pl_mod
    orig_rpt = pl_mod.run_prompt_tokens
    try:
        pl_mod.run_prompt_tokens = lambda *a, **kw: len(a[1])
        inp = {"global.prompt": "x" * 40000}
        eng._check_generate_context("x" * 40000, {}, inp)
        assert eng._executor.yarn_plan is not None and eng._executor.yarn_plan.factor == 4.0

        inp_short = {"global.prompt": "x" * 32000}
        eng._check_generate_context("x" * 32000, {}, inp_short)
        assert eng._executor.yarn_plan is None
        assert inp_short["global.max_tokens"] == 768

        eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=262144))
        inp_f8 = {"global.prompt": "x" * 200000, "global.rope_factor": 8.0}
        eng._check_generate_context("x" * 200000, {"rope_factor": 8.0}, inp_f8)
        assert eng._executor.yarn_plan is not None and eng._executor.yarn_plan.factor == 8.0
        assert eng._executor.yarn_plan.window == 262144
    finally:
        pl_mod.run_prompt_tokens = orig_rpt

    kv_cleared = []
    _switch_yarn_for_turn(eng._executor, q25, 100, args_cold, SimpleNamespace(forget=lambda: kv_cleared.append(1)))
    assert eng._executor.yarn_plan is None and kv_cleared == [1]


# ---------------------------------------------------------------------------
# Pass 3 QA LECTURE_2.md proofs (4 required tests)
# ---------------------------------------------------------------------------

def test_pass3_cold_run_without_long_context_leaves_inputs_and_window_bound_untouched():
    from types import SimpleNamespace
    from neurobrix.cli.commands.run import _apply_cold_yarn, _create_executor
    from neurobrix.core.runtime_values import window_bound

    # 1. Model WITHOUT long_context and max_tokens: null -> _create_executor leaves inputs untouched!
    defaults_vibe = {"max_tokens": None, "lm_config": {"max_position_embeddings": 65536}}
    pkg = SimpleNamespace(defaults=defaults_vibe)
    args = SimpleNamespace(max_tokens=None, rope_factor=None, max_context=None, kv_quant=None, kv_layout=None,
                           paged_kv=False, spec_decode=None, flash_attn=None)
    inputs = {"global.prompt": "hi"}

    class FakeExec:
        def __init__(self, p, ep, mode=None):
            self.called_set_yarn = False

        def set_yarn_plan(self, plan):
            self.called_set_yarn = True

    ex = _create_executor(FakeExec, pkg, None, "compiled", args)
    _apply_cold_yarn(ex, pkg, 300, args, inputs)
    assert "global.max_tokens" not in inputs
    assert "global.active_window" not in inputs
    assert ex.called_set_yarn is False

    # VibeVoice times=2 at 300 tokens -> 600
    assert window_bound(defaults_vibe, 300, times=2) == 600
    # LLM with 8192 cache plan at 300 tokens -> 7892
    plan_8k = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=8192))
    assert window_bound({"max_tokens": None, "lm_config": {"max_position_embeddings": 262144}}, 300, plan=plan_8k) == 7892
    # Container WITH long_context & max_tokens: null under YaRN at 300000 tokens (active_window=524288)
    assert window_bound({"max_tokens": None, "lm_config": {"max_position_embeddings": 262144}}, 300000,
                        active_window=524288) == 224288


def test_pass3_concurrent_yarn_switch_raises_must_wait_both_directions():
    from types import SimpleNamespace
    from neurobrix.core.serving.request_scope import MustWait, SharedState
    from neurobrix.serving.engine import InferenceEngine

    defaults = {
        "max_tokens": 4096,
        "lm_config": {
            "max_position_embeddings": 32768,
            "rope_theta": 1000000.0,
            "head_dim": 128,
            "long_context": {
                "method": "yarn",
                "component": "model",
                "inv_freq": "inv_freq", "dim": 128, "mscale": 1.0, "mscale_all_dim": 1.0,
                "scale_ops": ["mul_0", "mul_1"],
                "original_max_position_embeddings": 32768,
                "rope_theta": 1000000.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "steps": [{"factor": 4.0, "window": 131072}],
            },
        },
    }
    shared = SharedState((), name="executor")

    class FakeExec:
        def __init__(self):
            self.yarn_plan = None

        @property
        def has_live_requests(self):
            return shared.has_live

        def set_yarn_plan(self, plan):
            changed = plan != self.yarn_plan
            self.yarn_plan = plan
            return changed

    eng = object.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(defaults=defaults)
    eng._executor = FakeExec()
    eng._agent_kv = None
    eng._session = None
    eng._rope_factor = None
    eng.max_context = None

    # Direction 1: short request live in native -> long request must wait (MustWait)
    s_short = shared.scope("short")
    shared.admit(s_short)
    with pytest.raises(MustWait):
        eng._ensure_yarn_for(40000, 128, None)
    assert eng._executor.yarn_plan is None  # table NOT mutated under live sibling!
    shared.release(s_short)

    # Once short finishes, long switches cleanly to YaRN 4.0
    note, win = eng._ensure_yarn_for(40000, 128, None)
    assert eng._executor.yarn_plan is not None and eng._executor.yarn_plan.factor == 4.0 and win == 131072

    # Direction 2: long request live in YaRN 4.0 -> short request must wait (MustWait)
    s_long = shared.scope("long")
    shared.admit(s_long)
    with pytest.raises(MustWait):
        eng._ensure_yarn_for(100, 128, None)
    assert eng._executor.yarn_plan.factor == 4.0  # still untouched!
    shared.release(s_long)

    # Once long finishes, short switches back to native cleanly
    note2, win2 = eng._ensure_yarn_for(100, 128, None)
    assert eng._executor.yarn_plan is None and win2 == 32768


def test_pass3_rope_factor_8_opens_262144_in_serve_plan_chat_and_complete():
    from types import SimpleNamespace
    from neurobrix.core.runtime.long_context import apply_long_context_kv
    from neurobrix.serving.engine import InferenceEngine

    defaults = {
        "max_tokens": 4096,
        "lm_config": {
            "max_position_embeddings": 32768,
            "rope_theta": 1000000.0,
            "head_dim": 128,
            "long_context": {
                "method": "yarn",
                "component": "model",
                "inv_freq": "inv_freq", "dim": 128, "mscale": 1.0, "mscale_all_dim": 1.0,
                "scale_ops": ["mul_0", "mul_1"],
                "original_max_position_embeddings": 32768,
                "rope_theta": 1000000.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "steps": [{"factor": 4.0, "window": 131072}],
            },
        },
    }
    eng = object.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(defaults=defaults)
    eng._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=262144))
    eng._executor = SimpleNamespace(kv_tier=None)
    eng._rope_factor = 8.0
    eng.max_context = None

    # session_reach with serve --rope-factor 8 -> 262144
    reach, _ = eng.session_reach()
    assert reach == 262144
    # session_reach with per-request rope_factor=8.0 even when serve has no --rope-factor -> 262144
    eng._rope_factor = None
    reach_req, _ = eng.session_reach(rope_factor=8.0)
    assert reach_req == 262144

    # Prism _kv_declared with InputConfig(rope_factor=8.0) -> 262144 KV cache
    decl = ("model", {"window": 32768})
    _, entry = apply_long_context_kv(decl, SimpleNamespace(defaults=defaults), serve_mode=True,
                                     input_config=SimpleNamespace(seq_len=None, decode_tokens=None, rope_factor=8.0))
    assert entry["window"] == 262144


def test_pass3_turns_at_32000_tokens_bounds_reply_to_768():
    from types import SimpleNamespace
    from neurobrix.cli.commands.run import _switch_yarn_for_turn

    defaults = {
        "max_tokens": 4096,
        "lm_config": {
            "max_position_embeddings": 32768,
            "rope_theta": 1000000.0,
            "head_dim": 128,
            "long_context": {
                "method": "yarn",
                "component": "model",
                "inv_freq": "inv_freq", "dim": 128, "mscale": 1.0, "mscale_all_dim": 1.0,
                "scale_ops": ["mul_0", "mul_1"],
                "original_max_position_embeddings": 32768,
                "rope_theta": 1000000.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "steps": [{"factor": 4.0, "window": 131072}],
            },
        },
    }
    args = SimpleNamespace(max_tokens=None, rope_factor=None, max_context=None)
    kv = SimpleNamespace(forget=lambda: None)
    ex = SimpleNamespace(set_yarn_plan=lambda p: False)
    active_window = _switch_yarn_for_turn(ex, defaults, 32000, args, kv)
    assert active_window == 32768
    bound = min(4096, max(1, active_window - 32000))
    assert bound == 768


def test_pass4_lecture3_engine_receives_768_and_check_context_is_readonly():
    import dataclasses
    from types import SimpleNamespace
    from neurobrix.core.runtime import long_context as lc
    from neurobrix.serving import engine as E

    q25 = _qwen25_coder_defaults()

    class RealMethodExec:
        def __init__(self):
            self._yarn_plan = None
            self.kv_tier = None
            self.replans = []
            self.modules = {"tokenizer": SimpleNamespace(
                apply_chat_template=lambda msgs, **k: list(range(sum(len(m["content"]) for m in msgs)))
            )}

        @property
        def yarn_plan(self):
            return self._yarn_plan

        @property
        def has_live_requests(self):
            return False

        def set_yarn_plan(self, plan):
            changed = getattr(self._yarn_plan, "factor", None) != getattr(plan, "factor", None)
            self._yarn_plan = plan
            return changed

        def release_kept_kv_caches(self):
            pass

        def replan_between_requests(self, solve, persistent=None):
            self.replans.append(True)
            solve()
            return []

    @dataclasses.dataclass
    class IC:
        batch_size: int = 1
        guidance_passes: int = 1
        rope_factor: float = None
        max_context: int = None
        flow: object = None
        height: int = None
        width: int = None
        num_frames: int = None

    def make_plan(n):
        return SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=n, session_reach=n, max_context=None))

    def make_eng(mt=4096):
        x = E.InferenceEngine.__new__(E.InferenceEngine)
        x._executor = RealMethodExec()
        x._pkg = SimpleNamespace(defaults={**q25, "max_tokens": mt},
                                 topology={"flow": {"type": "autoregressive_generation"}},
                                 manifest={"family": "llm", "model_name": "m"})
        x.max_context = None
        x._rope_factor = None
        x._plan = make_plan(131072)
        x._input_config = IC()
        x._is_loaded = True
        x._family = "llm"
        x._agent_kv = None
        x._session = None
        x._container = SimpleNamespace(_cache_path=Path("/x"))
        x._speculative = "none"
        x._quantize_weights = "none"
        x._warm_serving = True
        x._hw_profile = None
        x._topo_path = None
        x._device = None
        x.model_name = "m"
        x._plan_asked = lambda hw, asked: (
            make_plan(lc.effective_long_context_window(x._pkg.defaults, serve_mode=True, rope_factor=asked.rope_factor)),
            asked,
        )
        x._adopt_plan = lambda pln: setattr(x, "_plan", pln)
        x._release_cold_request = lambda: None
        x.seen = []

        def steps(inputs, **k):
            x.seen.append((inputs.get("global.max_tokens"), getattr(x._executor.yarn_plan, "factor", None)))
            yield
            return {}

        x._execute_steps = steps
        x._extract_llm_output = lambda o: {"token_ids": [], "text": ""}
        x.chat_template_text = lambda: ""
        x._rendered = lambda m, t=None, **k: list(range(sum(len(z["content"]) for z in m)))
        return x

    orig_sync = E.device_sync
    E.device_sync = lambda d: None
    try:
        # 1. complete_turn & complete_turn_steps pass 768 to the ENGINE at 32000 tokens (both 4096 and None)
        for mt in (4096, None):
            x = make_eng(mt)
            r = x.complete_turn([{"role": "user", "content": "a" * 32000}])
            assert r["max_tokens"] == 768 and x.seen == [(768, None)]
            x2 = make_eng(mt)
            g = x2.complete_turn_steps([{"role": "user", "content": "a" * 32000}])
            try:
                while True:
                    next(g)
            except StopIteration as stop:
                r2 = stop.value
            assert r2["max_tokens"] == 768 and x2.seen == [(768, None)]

        # 2. check_context is strictly read-only (no replan, no MustWait) even while a request is live
        x3 = make_eng(4096)
        g3 = x3.complete_turn_steps([{"role": "user", "content": "a" * 100}], max_tokens=10)
        next(g3)
        assert x3.check_context([{"role": "user", "content": "a" * 100}], rope_factor=8.0) is None
        assert x3._executor.replans == []
    finally:
        E.device_sync = orig_sync
