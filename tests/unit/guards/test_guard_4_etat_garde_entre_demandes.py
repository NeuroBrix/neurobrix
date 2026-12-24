"""Guard 4 (etat_garde_entre_demandes): generic warm multi-request tests (with -> without -> with) on stateful objects.

Covers the recurring family (3 lessons: #3871 r3334, #3889 r3394, #3889 r3399):
- LoRA (both PyTorch and NumPy/Triton weight dicts): warm with LoRA -> without LoRA (weights restored bitwise)
  -> with LoRA again, PLUS failing on a bad-shape 2nd weight must restore the 1st weight cleanly.
- Detail / per-request options on a warm `InferenceEngine` (`_request_inputs` + `_decode_inputs`):
  warm with `motion_score`/`negative_prompt`/`lora_scale` and `temperature`/`enable_thinking`
  -> without (zero carryover in executor inputs) -> with again (identical executor inputs).
- Long-context method switching on a warm `InferenceEngine` (`_ensure_yarn_for`, lesson #3871 / #3842):
  warm with `rope_factor=2.0` -> without (back to native RoPE, KV forgotten before first token) -> with again,
  PLUS live sibling guard (`MustWait` leaves `yarn_plan` and KV untouched).
"""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from neurobrix.core.module.weights.user_lora import LoraDelta, apply_lora_to_weights_dict
from neurobrix.core.serving.request_scope import MustWait
from neurobrix.serving.engine import InferenceEngine, _ReadKeys
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import LLM, THINKS, _container


def _make_weights_np():
    return {
        "layer0.weight": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "layer1.weight": np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
    }


def _deltas_good():
    d0 = np.array([[0.5, 0.0], [1.0, 0.0]], dtype=np.float32)
    d1 = np.array([[0.25, 0.0], [0.5, 0.0]], dtype=np.float32)
    return [
        LoraDelta(target_key="layer0.weight", delta_f32=d0, fused_slice=None),
        LoraDelta(target_key="layer1.weight", delta_f32=d1, fused_slice=None),
    ]


def _deltas_bad_second_weight():
    d0 = np.array([[0.5, 0.0], [1.0, 0.0]], dtype=np.float32)
    bad_d1 = np.ones((2, 99), dtype=np.float32)
    return [
        LoraDelta(target_key="layer0.weight", delta_f32=d0, fused_slice=None),
        LoraDelta(target_key="layer1.weight", delta_f32=bad_d1, fused_slice=None),
    ]


def test_warm_lora_with_without_with_and_atomic_rollback_numpy():
    """Generic warm sequence (with -> without -> with -> failed 2nd weight) on numpy/Triton weight dicts."""
    orig = _make_weights_np()
    weights = {k: v.copy() for k, v in orig.items()}
    def to_np(t):
        return t.astype(np.float32)
    def from_np(arr, tmpl):
        return arr.astype(tmpl.dtype)

    restores = apply_lora_to_weights_dict(weights, _deltas_good(), to_f32_np=to_np, from_f32_np=from_np)
    assert not np.allclose(weights["layer0.weight"], orig["layer0.weight"])
    first_with = {k: v.copy() for k, v in weights.items()}

    weights.update(restores)
    for k in orig:
        np.testing.assert_array_equal(weights[k], orig[k])

    restores2 = apply_lora_to_weights_dict(weights, _deltas_good(), to_f32_np=to_np, from_f32_np=from_np)
    for k in orig:
        np.testing.assert_array_equal(weights[k], first_with[k])
    weights.update(restores2)
    for k in orig:
        np.testing.assert_array_equal(weights[k], orig[k])

    with pytest.raises((ValueError, RuntimeError)):
        apply_lora_to_weights_dict(weights, _deltas_bad_second_weight(), to_f32_np=to_np, from_f32_np=from_np)
    for k in orig:
        np.testing.assert_array_equal(weights[k], orig[k])


def test_warm_lora_with_without_with_and_atomic_rollback_pytorch():
    """Same warm sequence (with -> without -> with -> failed 2nd weight) on PyTorch tensors."""
    torch = pytest.importorskip("torch")
    orig = {k: torch.from_numpy(v.copy()) for k, v in _make_weights_np().items()}
    weights = {k: v.clone() for k, v in orig.items()}
    def to_np(t):
        return t.detach().cpu().float().numpy()
    def from_np(arr, tmpl):
        return torch.from_numpy(arr).to(dtype=tmpl.dtype, device=tmpl.device)

    restores = apply_lora_to_weights_dict(weights, _deltas_good(), to_f32_np=to_np, from_f32_np=from_np)
    assert not torch.equal(weights["layer0.weight"], orig["layer0.weight"])
    first_with = {k: v.clone() for k, v in weights.items()}

    weights.update(restores)
    for k in orig:
        assert torch.equal(weights[k], orig[k])

    restores2 = apply_lora_to_weights_dict(weights, _deltas_good(), to_f32_np=to_np, from_f32_np=from_np)
    for k in orig:
        assert torch.equal(weights[k], first_with[k])
    weights.update(restores2)

    with pytest.raises((ValueError, RuntimeError)):
        apply_lora_to_weights_dict(weights, _deltas_bad_second_weight(), to_f32_np=to_np, from_f32_np=from_np)
    for k in orig:
        assert torch.equal(weights[k], orig[k])


def test_warm_engine_detail_and_decode_options_with_without_with(tmp_path):
    """Warm `InferenceEngine` (`_request_inputs`): detail & decoding options leave zero carryover across requests."""
    vid = _container(
        tmp_path / "vid",
        "video",
        {"type": "iterative_process", "loop": {"components": ["denoiser"]}},
        denoiser={"guidance_mode": "cfg", "cfg_formula": "uncond_plus_scale_diff"},
        defaults={
            "height": 480,
            "width": 832,
            "num_frames": 17,
            "fps": 16,
            "guidance_scale": 5.0,
            "motion_score": {"default": 4},
        },
    )
    eng_vid = object.__new__(InferenceEngine)
    eng_vid._pkg = SimpleNamespace(
        cache_path=vid.cache_path,
        manifest={"model_name": vid.name, "family": "video"},
        topology=vid.topology,
        defaults=vid.defaults,
    )
    eng_vid._container = SimpleNamespace(_cache_path=vid.cache_path, cache_path=vid.cache_path)

    inp_with_1, _ = eng_vid._request_inputs("a dog", _ReadKeys({"motion_score": "7", "negative_prompt": "blurry", "lora_path": "/a.safetensors", "lora_scale": 0.75}))
    inp_without, _ = eng_vid._request_inputs("a dog", _ReadKeys({}))
    inp_with_2, _ = eng_vid._request_inputs("a dog", _ReadKeys({"motion_score": "7", "negative_prompt": "blurry", "lora_path": "/a.safetensors", "lora_scale": 0.75}))

    assert inp_with_1["global.motion_score"] == "7"
    assert inp_with_1["global.negative_prompt"] == "blurry"
    assert inp_with_1["global.lora_scale"] == 0.75
    assert "global.motion_score" not in inp_without
    assert "global.negative_prompt" not in inp_without
    assert "global.lora_scale" not in inp_without
    assert inp_with_2 == inp_with_1

    llm = _container(tmp_path / "llm", "llm", LLM, template=THINKS, defaults={"max_context": 4096})
    eng_llm = object.__new__(InferenceEngine)
    eng_llm._pkg = SimpleNamespace(
        cache_path=llm.cache_path,
        manifest={"model_name": llm.name, "family": "llm"},
        topology=llm.topology,
        defaults=llm.defaults,
    )
    eng_llm._container = SimpleNamespace(_cache_path=llm.cache_path, cache_path=llm.cache_path)
    dec_1, _ = eng_llm._request_inputs("one", _ReadKeys({"temperature": 0.5, "enable_thinking": True}))
    dec_2, _ = eng_llm._request_inputs("two", _ReadKeys({}))
    dec_3, _ = eng_llm._request_inputs("one", _ReadKeys({"temperature": 0.5, "enable_thinking": True}))
    assert dec_1["global.temperature"] == 0.5 and dec_1["global.enable_thinking"] is True
    assert "global.temperature" not in dec_2 and "global.enable_thinking" not in dec_2
    assert dec_3 == dec_1


def test_warm_engine_method_switch_with_without_with_forgets_kv_and_guards_live_requests():
    """Warm `InferenceEngine._ensure_yarn_for` (lesson #3871 / #3842): with -> without -> with + MustWait guard."""
    class _StatefulExecutor:
        def __init__(self):
            self.yarn_plan = None
            self.switches = []

        def set_yarn_plan(self, plan):
            if plan == self.yarn_plan:
                return False
            self.yarn_plan = plan
            self.switches.append(getattr(plan, "factor", None))
            return True

    class _StatefulKV:
        def __init__(self):
            self.forgets = 0

        def forget(self):
            self.forgets += 1

    eng = object.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(
        defaults={
            "max_context": 16384,
            "lm_config": {
                "max_position_embeddings": 4096,
                "rope_theta": 10000.0,
                "long_context": {
                    "method": "yarn",
                    "original_max_position_embeddings": 4096,
                    "steps": [{"factor": 2.0, "window": 8192}, {"factor": 4.0, "window": 16384}],
                    "component": "decoder",
                    "inv_freq": "inv_freq",
                    "scale_ops": ["op0", "op1"],
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                },
            },
        }
    )
    eng._rope_factor = None
    eng.max_context = None
    eng._executor = _StatefulExecutor()
    eng._agent_kv = _StatefulKV()
    eng._session = SimpleNamespace(kv=_StatefulKV())
    live = {"active": False}
    eng._has_live_requests = lambda: live["active"]

    # 1. WITH method (YaRN factor=2.0) -> switches plan & clears KV before first token
    note1, win1 = eng._ensure_yarn_for(prompt_tokens=100, request_max_tokens=64, rope_factor=2.0)
    assert note1 is not None and "YaRN" in note1
    assert eng._executor.yarn_plan is not None and eng._executor.yarn_plan.factor == 2.0
    assert win1 == 8192
    assert eng._agent_kv.forgets == 1 and eng._session.kv.forgets == 1

    # 2. WITHOUT method (native window) -> restores native RoPE (None) & clears KV so YaRN KV is never reused
    note2, win2 = eng._ensure_yarn_for(prompt_tokens=100, request_max_tokens=64, rope_factor=None)
    assert note2 is not None and "native" in note2
    assert eng._executor.yarn_plan is None
    assert win2 == 4096
    assert eng._agent_kv.forgets == 2 and eng._session.kv.forgets == 2

    # 3. WITH method again -> switches back to YaRN factor=2.0 & clears KV
    note3, win3 = eng._ensure_yarn_for(prompt_tokens=100, request_max_tokens=64, rope_factor=2.0)
    assert note3 is not None and eng._executor.yarn_plan.factor == 2.0 and win3 == 8192
    assert eng._agent_kv.forgets == 3 and eng._session.kv.forgets == 3
    assert eng._executor.switches == [2.0, None, 2.0]

    # 4. Live sibling request active -> switching method raises MustWait and leaves plan & KV untouched
    live["active"] = True
    with pytest.raises(MustWait):
        eng._ensure_yarn_for(prompt_tokens=100, request_max_tokens=64, rope_factor=None)
    assert eng._executor.yarn_plan.factor == 2.0
    assert eng._agent_kv.forgets == 3 and eng._session.kv.forgets == 3
