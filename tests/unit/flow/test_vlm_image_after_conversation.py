"""Session isolation between VLM cached conversation and full-context image generation (both branches).

Covers #4168:
- After a 1-token conversation (_is_prefill stays True) or a multi-token conversation (>= 2 tokens,
  _is_prefill=False and PyTorch _decode_actual_seq_len=1), _run_image_gen_splice and
  _translate_image_gen_turn release the decoder KV cache before running the full-context LM pass.
- Without the release, PyTorch silently corrupts gen_hidden (no exception!) after both 1-token and
  multi-token conversations, while Triton silently corrupts after 1 token and raises
  PagedKVCache.decode after >= 2 tokens.
- With the release, the image pass sees zero KV interceptors, matches a fresh executor bit-for-bit,
  and a subsequent conversation turn re-opens its cache and matches a fresh conversation bit-for-bit.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _np_causal_sdpa(q: np.ndarray, k: np.ndarray, v: np.ndarray, *, is_causal: bool = True) -> np.ndarray:
    """Exact float32 reference SDPA [B, H, Sq, D] x [B, H, Sk, D] -> [B, H, Sq, D]."""
    scale = 1.0 / np.sqrt(float(q.shape[-1]))
    scores = np.matmul(q, np.swapaxes(k, -2, -1)) * scale
    if is_causal:
        sq, sk = q.shape[-2], k.shape[-2]
        mask = np.triu(np.ones((sq, sk), dtype=bool), k=1 + max(0, sk - sq))
        scores = np.where(mask, -1e9, scores)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v).astype(np.float32)


class _CpuTritonTensor:
    """Minimal CPU Tensor stand-in for Triton zero-torch unit tests."""

    def __init__(self, arr: np.ndarray, nbx_dtype=None):
        self._a = np.asarray(arr, dtype=np.float32 if np.issubdtype(np.asarray(arr).dtype, np.floating) else np.asarray(arr).dtype)
        self.shape = self._a.shape
        self.ndim = self._a.ndim
        self.nbx_dtype = nbx_dtype if nbx_dtype is not None else "float32"

    def narrow(self, dim: int, start: int, length: int):
        sl = [slice(None)] * self._a.ndim
        sl[dim] = slice(start, start + length)
        return _CpuTritonTensor(self._a[tuple(sl)], self.nbx_dtype)

    def contiguous(self):
        return _CpuTritonTensor(np.ascontiguousarray(self._a), self.nbx_dtype)

    def float(self):
        return _CpuTritonTensor(self._a.astype(np.float32), "float32")

    def to(self, dtype=None):
        return _CpuTritonTensor(self._a.copy(), dtype if dtype is not None else self.nbx_dtype)

    def numpy(self):
        return self._a


class _CpuTritonPagedKVCache:
    """CPU shim matching triton/kv_cache.py PagedKVCache prefill/decode/release contract."""

    def __init__(self, num_layers: int = 1, num_kv_heads: int = 2, dtype="float32"):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.dtype = dtype
        self.max_cache_len = 64
        self._k: dict[int, np.ndarray] = {}
        self._v: dict[int, np.ndarray] = {}
        self.released = False

    def prefill(self, layer_idx: int, k: _CpuTritonTensor, v: _CpuTritonTensor):
        if layer_idx in self._k:
            self._k[layer_idx] = np.concatenate([self._k[layer_idx], k._a], axis=2)
            self._v[layer_idx] = np.concatenate([self._v[layer_idx], v._a], axis=2)
        else:
            self._k[layer_idx] = k._a.copy()
            self._v[layer_idx] = v._a.copy()
        return self._k[layer_idx], self._v[layer_idx]

    def decode(self, layer_idx: int, q: _CpuTritonTensor, k: _CpuTritonTensor, v: _CpuTritonTensor,
               scale: float, q_round=None, window=None):
        n_new = int(k.shape[2])
        if n_new != 1:
            raise RuntimeError(f"PagedKVCache.decode: {n_new} new positions - a decode step brings one")
        self._k[layer_idx] = np.concatenate([self._k[layer_idx], k._a], axis=2)
        self._v[layer_idx] = np.concatenate([self._v[layer_idx], v._a], axis=2)
        out = _np_causal_sdpa(q._a, self._k[layer_idx], self._v[layer_idx], is_causal=False)
        return _CpuTritonTensor(out, self.dtype)

    def get_seq_len(self) -> int:
        return int(self._k[0].shape[2]) if 0 in self._k else 0

    get_cache_len = get_seq_len

    def reset(self) -> None:
        self._k.clear()
        self._v.clear()

    def release(self) -> int:
        self.released = True
        self._k.clear()
        self._v.clear()
        return 0


class _SessionLMExecutor:
    """Minimal LM executor holding op-uid interceptors and running 1-layer self-attention."""

    def __init__(self, lm_tensors: dict):
        self._dag = {"tensors": lm_tensors}
        self._op_uid_interceptors: dict = {}
        self.hooks_seen_per_call: list[list[str]] = []

    def register_op_uid_interceptors(self, mapping: dict) -> None:
        self._op_uid_interceptors.update(mapping)

    def drop_op_uid_interceptors(self, uids) -> None:
        for u in uids:
            self._op_uid_interceptors.pop(u, None)


def _make_container_specs():
    topology = {
        "components": {"lm": {"role": "lm"}},
        "flow": {
            "type": "vlm",
            "vlm": {
                "lm_component": "lm",
                "vision_component": "vision",
                "image_token_id": 90,
                "video_token_id": 91,
                "audio_token_id": 92,
            },
            "image_gen": {
                "img_gen_scales": [1, 2],
                "query_tokens_constant": "qt",
            },
        },
    }
    defaults = {
        "lm_config": {
            "image_token_id": 90,
            "image_start_token_id": 93,
            "image_end_token_id": 94,
        },
        "prompt_translation": {
            "when": "holds_chinese",
            "prefix": "Translate: ",
            "max_new_tokens": 3,
            "by": "condition_lm",
        },
    }
    return topology, defaults


def _token_table(hidden: int) -> np.ndarray:
    rng = np.random.default_rng(20261228)
    return rng.standard_normal((128, hidden)).astype(np.float32)


def _build_session(branch: str, tmp_path, monkeypatch, *, translate_prompt: bool = False):
    H, n_heads, head_dim = 8, 2, 4
    table = _token_table(H)
    topology, defaults = _make_container_specs()
    lm_tensors = {
        f"input::{n}": {"shape": [3, 1, 4] if n == "position_ids" else [1, 4, H]}
        for n in ("inputs_embeds", "position_ids", "image_pos_masks", "image_embeds", "audio_pos_masks", "audio_embeds")
    }
    lm_exec = _SessionLMExecutor(lm_tensors)
    resolved: dict = {"global.mode": "image", "global.prompt": "red lighthouse", "global.translate_prompt": translate_prompt}
    captured: dict = {}
    last_out: list = [None]

    class _Tok:
        eos_token_id = 2

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(f"t{i}" for i in ids)

    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        from neurobrix.pytorch.core.flow import image_gen as ig_mod
        from neurobrix.pytorch.core.flow import vlm as vlm_mod
        from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheAttentionWrapper, KVCacheConfig
        from neurobrix.core.flow.decoder_cache import DecodeSteps

        def _embed(tok_ids):
            arr = table[np.asarray(tok_ids, dtype=np.int64)][None, :, :]
            return torch.from_numpy(arr.copy())

        def _logits(h):
            # Deterministic next token driven by the attention output row
            v = h[0, -1, :].detach().cpu().numpy()
            tok = int(np.argmax(np.abs(v))) + 10
            out = np.full((1, 1, 64), -10.0, dtype=np.float32)
            out[0, 0, tok] = 10.0
            return torch.from_numpy(out)

        def _exec_lm(name, method, step):
            assert name == "lm"
            lm_exec.hooks_seen_per_call.append(sorted(lm_exec._op_uid_interceptors.keys()))
            x = resolved["inputs_embeds"]  # [1, S, H]
            q = x.view(1, x.shape[1], n_heads, head_dim).transpose(1, 2).contiguous()
            k = (x * 1.25 + 0.1).view(1, x.shape[1], n_heads, head_dim).transpose(1, 2).contiguous()
            v = (x * 0.75 - 0.2).view(1, x.shape[1], n_heads, head_dim).transpose(1, 2).contiguous()
            hook = lm_exec._op_uid_interceptors.get("sdpa::0")
            if hook is not None:
                attn = hook(q, k, v, is_causal=True, layer_idx=0, k_pre_transposed=False, v_pre_transposed=False)
            else:
                attn = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            last_out[0] = attn.transpose(1, 2).contiguous().view(1, x.shape[1], H)

        ctx = SimpleNamespace(
            pkg=SimpleNamespace(topology=topology, defaults=defaults, cache_path=tmp_path, manifest={"model_name": "test"}),
            variable_resolver=SimpleNamespace(resolved=resolved),
            primary_device="cpu",
            executors={"lm": lm_exec},
            modules={"tokenizer": _Tok()},
            persistent_mode=True,
            plan=None,
            compute_dtype=lambda name: torch.float32,
        )
        handler = vlm_mod.VLMEngine.__new__(vlm_mod.VLMEngine)
        handler.ctx = ctx
        handler._execute_component = _exec_lm
        handler._get_component_output = lambda name: last_out[0]
        handler._resolved_with_the_prefilled_ids = lambda gen_ids: {"gen_ids": gen_ids}
        monkeypatch.setattr(ig_mod.ImageGenLeg, "_load_query_tokens", lambda self: {
            f"qt.{s}x{s}": torch.from_numpy(table[50 + s : 50 + s + s * s].copy()) for s in (1, 2)
        })
        monkeypatch.setattr(ig_mod.ImageGenLeg, "run", lambda self, payload: captured.update(payload))

        def _open_conv_cache():
            cfg = KVCacheConfig(num_layers=1, num_kv_heads=n_heads, k_head_dim=head_dim, v_head_dim=head_dim,
                                max_cache_len=64, dtype="float32", page_tokens=16)
            wrapper = KVCacheAttentionWrapper(cfg, num_heads=n_heads)
            lm_exec._decoder_kv_wrapper = wrapper
            lm_exec.register_op_uid_interceptors({"sdpa::0": wrapper.intercept_attention})
            return DecodeSteps(wrapper)

        def _run_conv(prompt_ids: list[int], n_tokens: int) -> np.ndarray:
            steps = _open_conv_cache()
            cur = _embed(prompt_ids)
            outs = []
            for step_i in range(n_tokens):
                for _lo, _hi in steps.passes(int(cur.shape[1])):
                    fed = cur[:, _lo:_hi] if steps.one_token else cur
                    resolved["inputs_embeds"] = fed
                    _exec_lm("lm", "forward", None)
                    if n_tokens > 1:
                        steps.after_run()
                    outs.append(last_out[0][:, -1:, :].detach().cpu().numpy().copy())
                if step_i + 1 < n_tokens:
                    tok = int(np.argmax(_logits(last_out[0]).detach().cpu().numpy()[0, -1, :]))
                    cur = torch.cat([cur, _embed([tok])], dim=1)
            return np.concatenate(outs, axis=1)

        def _run_image() -> np.ndarray:
            captured.clear()
            turn = SimpleNamespace(ids=[20, 21, 22], segments=lambda: [("text", 3, None)], spans=lambda *s: ())
            req = SimpleNamespace(messages=[{"role": "user", "content": "red lighthouse"}], visuals=(), sounds=())
            zero = torch.zeros(1, H, dtype=torch.float32)
            monkeypatch.setattr(vlm_mod, "placed_prompt", lambda c, v, msgs, vis, cnt: SimpleNamespace(
                ids=[20, 21, 22] if msgs == req.messages else [30, 31, 32],
                segments=lambda: [("text", 3, None)], spans=lambda *s: (),
            ))
            handler._run_image_gen_splice(
                topology["flow"]["vlm"], defaults, req, [], "lm", defaults["lm_config"],
                _embed, _logits, {2}, H, None, zero, zero, torch.float32, torch.device("cpu"), turn,
            )
            return captured["gen_hidden"].detach().cpu().numpy().copy()

        def _run_translate() -> list[int]:
            turn = SimpleNamespace(ids=[20, 21, 22], segments=lambda: [("text", 3, None)], spans=lambda *s: ())
            req = SimpleNamespace(messages=[{"role": "user", "content": "红灯塔"}], visuals=(), sounds=())
            zero = torch.zeros(1, H, dtype=torch.float32)
            seen_msgs = []
            monkeypatch.setattr(vlm_mod, "placed_prompt", lambda c, v, msgs, vis, cnt: (
                seen_msgs.append(msgs) or SimpleNamespace(ids=[30, 31], segments=lambda: [("text", 2, None)], spans=lambda *s: ())
            ))
            handler._translate_image_gen_turn(
                topology["flow"]["vlm"], defaults, req, [], "lm",
                _embed, _logits, {2}, H, zero, torch.device("cpu"), turn,
            )
            return seen_msgs[-1][0]["content"]

        return lm_exec, _run_conv, _run_image, _run_translate

    # ── Triton branch (zero torch) ──
    from neurobrix.triton.flow import image_gen as ig_mod
    from neurobrix.triton.flow import vlm as vlm_mod
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor
    from neurobrix.triton.flow.decoder_cache import DecodeSteps
    import nbxtensor.memory as nb_mem
    import nbxtensor.nn.functional as nb_nnf

    monkeypatch.setattr(vlm_mod.Tensor, "from_numpy", staticmethod(lambda arr, device=None: _CpuTritonTensor(arr)))
    monkeypatch.setattr(vlm_mod.nbxtensor, "cat", lambda xs, dim=0: _CpuTritonTensor(np.concatenate([x._a for x in xs], axis=dim)))
    monkeypatch.setattr(vlm_mod, "align_to_device", lambda t, ref: t)
    monkeypatch.setattr(nb_mem, "keys_seq_major", lambda q, k, k_pre_transposed=None: k)

    def _cpu_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, scale=None,
                  enable_gqa=False, k_pre_transposed=None, *, contract_half=False):
        k_arr = k._a
        if k_arr.ndim == 4 and q._a.ndim == 4:
            if k_pre_transposed is not None:
                if k_pre_transposed:
                    k_arr = np.swapaxes(k_arr, 2, 3)
            elif (k_arr.shape[2] == q._a.shape[3] and k_arr.shape[3] == q._a.shape[2]
                    and k_arr.shape[2] == q._a.shape[2]):
                raise RuntimeError(
                    f"scaled_dot_product_attention: K is square {tuple(k_arr.shape)} "
                    "with seq_len == head_dim, and no k_pre_transposed was passed"
                )
            elif k_arr.shape[2] == q._a.shape[3] and k_arr.shape[3] == q._a.shape[2]:
                k_arr = np.swapaxes(k_arr, 2, 3)
        return _CpuTritonTensor(_np_causal_sdpa(q._a, k_arr, v._a, is_causal=is_causal), q.nbx_dtype)

    monkeypatch.setattr(nb_nnf, "scaled_dot_product_attention", _cpu_sdpa)

    def _token_rows(ids_batch, dtype=None):
        arr = table[np.asarray(ids_batch, dtype=np.int64)]
        return _CpuTritonTensor(arr.copy())

    def _logits(h):
        v = h._a[0, -1, :]
        tok = int(np.argmax(np.abs(v))) + 10
        out = np.full((1, 1, 64), -10.0, dtype=np.float32)
        out[0, 0, tok] = 10.0
        return _CpuTritonTensor(out)

    def _exec_lm(name, method, step):
        assert name == "lm"
        lm_exec.hooks_seen_per_call.append(sorted(lm_exec._op_uid_interceptors.keys()))
        x = resolved["inputs_embeds"]._a  # [1, S, H]
        q = _CpuTritonTensor(np.transpose(x.reshape(1, x.shape[1], n_heads, head_dim), (0, 2, 1, 3)))
        k = _CpuTritonTensor(np.transpose((x * 1.25 + 0.1).reshape(1, x.shape[1], n_heads, head_dim), (0, 2, 1, 3)))
        v = _CpuTritonTensor(np.transpose((x * 0.75 - 0.2).reshape(1, x.shape[1], n_heads, head_dim), (0, 2, 1, 3)))
        hook = lm_exec._op_uid_interceptors.get("sdpa::0")
        if hook is not None:
            # Mirror real prefill-on-existing-cache corruption when _is_prefill stays True after 1 token
            if getattr(hook.__self__, "_is_prefill", False) and hook.__self__.cache.get_seq_len() > 0:
                k_full, v_full = hook.__self__.cache.prefill(0, k, v)
                attn = _CpuTritonTensor(_np_causal_sdpa(q._a, k_full, v_full, is_causal=True))
            else:
                attn = hook(q, k, v, is_causal=True, layer_idx=0)
        else:
            attn = _cpu_sdpa(q, k, v, is_causal=True, k_pre_transposed=False)
        last_out[0] = _CpuTritonTensor(np.transpose(attn._a, (0, 2, 1, 3)).reshape(1, x.shape[1], H))

    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology=topology, defaults=defaults, cache_path=tmp_path, manifest={"model_name": "test"}),
        variable_resolver=SimpleNamespace(resolved=resolved),
        primary_device="cpu",
        executors={"lm": lm_exec},
        modules={"tokenizer": _Tok()},
        persistent_mode=True,
        plan=None,
        compute_dtype=lambda name: "float32",
    )
    handler = vlm_mod.TritonVLMEngine.__new__(vlm_mod.TritonVLMEngine)
    handler.ctx = ctx
    handler._execute_component = _exec_lm
    handler._get_component_output = lambda name: last_out[0]
    handler._resolved_with_the_prefilled_ids = lambda gen_ids: {"gen_ids": gen_ids}
    monkeypatch.setattr(ig_mod.ImageGenLeg, "_load_query_tokens_np", lambda self: {
        f"qt.{s}x{s}": table[50 + s : 50 + s + s * s].copy() for s in (1, 2)
    })
    monkeypatch.setattr(ig_mod.ImageGenLeg, "run", lambda self, payload: captured.update(payload))

    def _open_conv_cache():
        cache = _CpuTritonPagedKVCache(num_layers=1, num_kv_heads=n_heads, dtype="float32")
        itc = TritonAttentionInterceptor(cache, num_heads=n_heads)
        lm_exec._decoder_kv_interceptor = itc
        lm_exec.register_op_uid_interceptors({"sdpa::0": itc.intercept})
        return DecodeSteps(itc)

    def _run_conv(prompt_ids: list[int], n_tokens: int) -> np.ndarray:
        steps = _open_conv_cache()
        cur = _token_rows([prompt_ids])
        outs = []
        for step_i in range(n_tokens):
            for _lo, _hi in steps.passes(int(cur.shape[1])):
                fed = cur.narrow(1, _lo, _hi - _lo) if steps.one_token else cur
                resolved["inputs_embeds"] = fed
                _exec_lm("lm", "forward", None)
                if n_tokens > 1:
                    steps.after_run()
                outs.append(last_out[0].narrow(1, int(last_out[0].shape[1]) - 1, 1)._a.copy())
            if step_i + 1 < n_tokens:
                tok = int(np.argmax(_logits(last_out[0])._a[0, -1, :]))
                cur = _CpuTritonTensor(np.concatenate([cur._a, _token_rows([[tok]])._a], axis=1))
        return np.concatenate(outs, axis=1)

    def _run_image() -> np.ndarray:
        captured.clear()
        turn = SimpleNamespace(ids=[20, 21, 22], segments=lambda: [("text", 3, None)], spans=lambda *s: ())
        req = SimpleNamespace(messages=[{"role": "user", "content": "red lighthouse"}], visuals=(), sounds=())
        zero = _CpuTritonTensor(np.zeros((1, H), dtype=np.float32))
        monkeypatch.setattr(vlm_mod, "placed_prompt", lambda c, v, msgs, vis, cnt: SimpleNamespace(
            ids=[20, 21, 22] if msgs == req.messages else [30, 31, 32],
            segments=lambda: [("text", 3, None)], spans=lambda *s: (),
        ))
        handler._run_image_gen_splice(
            topology["flow"]["vlm"], defaults, req, [], "lm", defaults["lm_config"],
            _token_rows, _logits, {2}, H, None, zero, zero, "float32", turn,
        )
        return captured["gen_hidden"]._a.copy()

    def _run_translate() -> str:
        turn = SimpleNamespace(ids=[20, 21, 22], segments=lambda: [("text", 3, None)], spans=lambda *s: ())
        req = SimpleNamespace(messages=[{"role": "user", "content": "红灯塔"}], visuals=(), sounds=())
        zero = _CpuTritonTensor(np.zeros((1, H), dtype=np.float32))
        seen_msgs = []
        monkeypatch.setattr(vlm_mod, "placed_prompt", lambda c, v, msgs, vis, cnt: (
            seen_msgs.append(msgs) or SimpleNamespace(ids=[30, 31], segments=lambda: [("text", 2, None)], spans=lambda *s: ())
        ))
        handler._translate_image_gen_turn(
            topology["flow"]["vlm"], defaults, req, [], "lm",
            _token_rows, "float32", _logits, {2}, H, zero, turn,
        )
        return seen_msgs[-1][0]["content"]

    return lm_exec, _run_conv, _run_image, _run_translate


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("conv_tokens", [1, 5])
def test_image_after_conversation_matches_fresh_executor_and_next_conversation_is_clean(branch, conv_tokens, tmp_path, monkeypatch):
    # Cold reference: fresh executor with no prior conversation
    _, _, run_image_fresh, _ = _build_session(branch, tmp_path, monkeypatch)
    ref_gen_hidden = run_image_fresh()

    _, run_conv_fresh, _, _ = _build_session(branch, tmp_path, monkeypatch)
    ref_conv2 = run_conv_fresh([40, 41, 42], 3)

    # Warm session: conversation (1 or 5 tokens) -> image -> conversation on the SAME executor
    lm_exec, run_conv, run_image, _ = _build_session(branch, tmp_path, monkeypatch)
    run_conv([5, 6, 7, 8], conv_tokens)
    assert "sdpa::0" in lm_exec._op_uid_interceptors

    lm_exec.hooks_seen_per_call.clear()
    session_gen_hidden = run_image()
    assert lm_exec.hooks_seen_per_call == [[]], f"Image pass saw stale KV hooks: {lm_exec.hooks_seen_per_call}"
    assert np.array_equal(session_gen_hidden, ref_gen_hidden)

    # Next conversation re-opens the decoder KV cache cleanly and matches a fresh conversation
    conv2 = run_conv([40, 41, 42], 3)
    assert "sdpa::0" in lm_exec._op_uid_interceptors
    assert np.array_equal(conv2, ref_conv2)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("conv_tokens", [1, 5])
def test_translate_prompt_after_conversation_releases_kv_and_matches_fresh(branch, conv_tokens, tmp_path, monkeypatch):
    _, _, _, run_translate_fresh = _build_session(branch, tmp_path, monkeypatch, translate_prompt=True)
    ref_translated = run_translate_fresh()

    lm_exec, run_conv, _, run_translate = _build_session(branch, tmp_path, monkeypatch, translate_prompt=True)
    run_conv([5, 6, 7, 8], conv_tokens)
    assert "sdpa::0" in lm_exec._op_uid_interceptors

    lm_exec.hooks_seen_per_call.clear()
    translated = run_translate()
    assert lm_exec.hooks_seen_per_call and all(h == [] for h in lm_exec.hooks_seen_per_call)
    assert translated == ref_translated


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("conv_tokens", [1, 5])
def test_without_release_pytorch_corrupts_silently_and_triton_fails(branch, conv_tokens, tmp_path, monkeypatch):
    """Mutant check: without release_decoder_kv_on_executor, PyTorch silently outputs wrong gen_hidden
    for both 1-token and 5-token conversations (no exception), while Triton corrupts after 1 token
    and raises PagedKVCache.decode after 5 tokens."""
    _, _, run_image_fresh, _ = _build_session(branch, tmp_path, monkeypatch)
    ref_gen_hidden = run_image_fresh()

    lm_exec, run_conv, run_image, _ = _build_session(branch, tmp_path, monkeypatch)
    run_conv([5, 6, 7, 8], conv_tokens)

    if branch == "pytorch":
        from neurobrix.pytorch.core.runtime import executor as exec_mod
    else:
        from neurobrix.triton.core.runtime import executor as exec_mod
    monkeypatch.setattr(exec_mod, "release_decoder_kv_on_executor", lambda ex: 0)

    if branch == "pytorch":
        # PyTorch NEVER raises (even after 5 tokens, _decode_actual_seq_len=1 truncates k/v to 1)
        # and silently produces a corrupted gen_hidden dominated by the prior conversation.
        bad_gen_hidden = run_image()
        assert not np.allclose(bad_gen_hidden, ref_gen_hidden, atol=1e-4)
    elif conv_tokens == 1:
        bad_gen_hidden = run_image()
        assert not np.allclose(bad_gen_hidden, ref_gen_hidden, atol=1e-4)
    else:
        with pytest.raises(RuntimeError, match="PagedKVCache.decode: .* new positions - a decode step brings one"):
            run_image()
