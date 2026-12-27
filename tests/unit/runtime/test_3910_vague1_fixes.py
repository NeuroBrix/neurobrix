"""Unit proofs for #3910 (Moteur Vague 1):
1. VariableResolver.resolve_pointer("runtime.batch_size") using ENGINE_BATCH_SIZE single source of truth
2. STT search & word_timestamps read from root of runtime/defaults.json
3. decoder_cache passes canonical dtype name (without "torch." prefix) to KVCacheConfig / paged_params
4. ForwardPassSteps._run_over_patches deduplicates aliased output keys by tensor identity id()
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.shared_steps import ForwardPassSteps
from neurobrix.core.flow.transducer import beam_config_of
from neurobrix.core.module.audio.stt_longform import _resolve_search_rules
from neurobrix.core.module.audio.stt_timing import word_timestamps_contract
from neurobrix.core.runtime.lm_facts import decode_sequences
from neurobrix.core.runtime.resolution.variable_resolver import VariableResolver
from neurobrix.core.runtime_values import ENGINE_BATCH_SIZE

try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False


def test_1_runtime_batch_size_uses_engine_setting_and_overrides():
    vr = VariableResolver({}, {}, None, {}, {}, device="cpu")
    assert vr.resolve_pointer("runtime.batch_size") == ENGINE_BATCH_SIZE == 1

    # -n 3 runs 3 batch-1 passes; runtime.batch_size must NEVER read global.num_images
    vr.set("global.num_images", 3)
    assert vr.resolve_pointer("runtime.batch_size") == ENGINE_BATCH_SIZE == 1

    vr.set("global.batch_size", 4)
    assert vr.resolve_pointer("runtime.batch_size") == 4

    # Other unknown runtime.<key> still refused by name
    with pytest.raises(RuntimeError, match="nonexistent_key"):
        vr.resolve_pointer("runtime.nonexistent_key")


def test_2_stt_search_and_word_timestamps_at_defaults_root():
    root_defaults = {
        "search": {"beam_size": 5, "best_of": 5, "patience": 1.0, "length_penalty": None},
        "word_timestamps": {"method": "cross_attention_dtw"},
    }
    beam, best, pat, lp = _resolve_search_rules(root_defaults, {"global.from_cli": True}, (0.0, 0.2), False)
    assert (beam, best, pat, lp) == (5, 5, 1.0, None)

    wt = word_timestamps_contract(root_defaults, expected_method="cross_attention_dtw")
    assert wt["method"] == "cross_attention_dtw"

    topo_ed = {"flow": {"type": "encoder_decoder"}}
    assert decode_sequences(topo_ed, root_defaults, {"global.from_cli": True}) == 5

    # Old nested defaults["generation"]["search"] / ["word_timestamps"] must NOT be accepted
    nested_only = {"generation": root_defaults}
    with pytest.raises(ContractRefusal, match="search"):
        _resolve_search_rules(nested_only, {"global.from_cli": True}, (0.0,), False)
    with pytest.raises(ContractRefusal, match="word_timestamps"):
        word_timestamps_contract(nested_only, expected_method="cross_attention_dtw")

    # Transducer root search
    tdt_defaults = {
        "search": {
            "strategy": "maes", "beam_size": 4, "score_norm": True,
            "softmax_temperature": 1.0, "maes_num_steps": 2,
            "maes_prefix_alpha": 1, "maes_expansion_gamma": 2.3,
            "maes_expansion_beta": 2, "ngram_lm_alpha": 0.0,
        },
    }
    cfg = beam_config_of(tdt_defaults, {"global.decoding_strategy": "maes"})
    assert cfg.strategy == "maes" and cfg.beam_size == 4
    with pytest.raises(ContractRefusal, match="search"):
        beam_config_of({"generation": tdt_defaults}, {"global.decoding_strategy": "maes"})


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch-only decoder_cache dtype test")
def test_3_decoder_cache_strips_torch_prefix_for_kv_cache_config(monkeypatch):
    from neurobrix.core.flow import decoder_cache
    from neurobrix.pytorch.core.dtype.config import get_torch_dtype

    seen_dtypes = []
    orig_paged = None

    class _FakeWrapper:
        def __init__(self, config, num_heads, masks):
            # Must be accepted by the real get_torch_dtype without widening its table!
            assert get_torch_dtype(config.dtype) == torch.float16
            seen_dtypes.append(config.dtype)
            self.config = config
            self.num_heads = num_heads
            self.masks = masks
            self.reset_called = False
        def reset_for_new_sequence(self):
            self.reset_called = True

    class _FakeCfg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    monkeypatch.setattr(
        "neurobrix.branch_door.names",
        lambda *a, **kw: (_FakeWrapper, _FakeCfg) if "KVCacheAttentionWrapper" in a else (lambda *x, **y: None,),
    )
    monkeypatch.setattr(
        "neurobrix.branch_door.module",
        lambda *a, **kw: SimpleNamespace(paged_params=lambda *pa, **pk: (seen_dtypes.append(pa[3]) or (16, False))),
    )
    monkeypatch.setattr(
        "neurobrix.core.runtime.lm_facts.decoder_cache_facts",
        lambda dag: SimpleNamespace(num_layers=2, num_kv_heads=4, k_head_dim=64, v_head_dim=64),
    )
    monkeypatch.setattr(
        "neurobrix.core.runtime.lm_facts.decoder_cache_from_plan",
        lambda _p, facts, max_tok, _n: SimpleNamespace(
            num_layers=2, num_kv_heads=4, k_head_dim=64, v_head_dim=64, max_cache_len=max_tok, prefill_chunk=None,
        ),
    )
    monkeypatch.setattr("neurobrix.core.runtime.lm_facts.decoder_masks", lambda *a, **kw: None)
    monkeypatch.setattr("neurobrix.core.flow.decoder_kv.decoder_self_attention_plan", lambda dag: {
        "num_heads": 4, "head_dim": 64, "num_layers": 2,
        "positions_input": True, "arange_uids": [], "position_slice_uids": [],
        "position_cumsum_uids": [], "cross_attn_uids": [],
    })
    monkeypatch.setattr(decoder_cache, "claim_for_uid_hooks", lambda _c: None)
    monkeypatch.setattr(decoder_cache, "_interceptor_of_each_op", lambda w, p, d: {})

    class _WeakNS(SimpleNamespace):
        pass

    fake_exec = _WeakNS(_dag={"ops": {}}, vendor="nvidia", arch="sm70", register_op_uid_interceptors=lambda x: None)
    fake_ctx = SimpleNamespace(
        executors={"decoder": fake_exec},
        compute_dtype=lambda _n: torch.float16,
        plan=SimpleNamespace(kv_cache_plan=None),
        pkg=SimpleNamespace(),
    )
    w = decoder_cache.open_decoder_cache(fake_ctx, "decoder", 128)
    assert w is not None
    assert seen_dtypes == ["float16", "float16"]


def test_4_forward_pass_patches_deduplicates_aliased_output_and_refuses_two_distinct(monkeypatch):
    class _Stub(ForwardPassSteps):
        def __init__(self, emit_two_distinct: bool):
            self.emit_two_distinct = emit_two_distinct
            self._resolved: Dict[str, Any] = {"global.image": np.ones((1, 3, 4, 4), dtype=np.float32)}
            self.ctx = SimpleNamespace(
                variable_resolver=SimpleNamespace(resolved=self._resolved),
                pkg=SimpleNamespace(topology={"components": {"model": {"inputs": {"x": "global.image"}}}}),
            )
        def _is_tensor(self, v):
            return isinstance(v, np.ndarray)
        def _host(self, v):
            return np.asarray(v, dtype=np.float32)
        def _like(self, arr, _ref):
            return np.asarray(arr, dtype=np.float32)
        def _execute_component(self, comp_name, _phase, _extra):
            tile = self._resolved["global.image"]
            out = tile * 2.0
            self._resolved[f"{comp_name}.output_0"] = out
            self._resolved[f"{comp_name}.output"] = (tile * 3.0) if self.emit_two_distinct else out

    monkeypatch.setattr("neurobrix.core.module.vision.input_processor.find_upscale_input_variable", lambda _t: "global.image")
    monkeypatch.setattr("neurobrix.core.runtime.output_dispatch.container_upscale_factor", lambda _p: 1)
    monkeypatch.setattr("neurobrix.core.module.vision.upscale_patches.run_over_patches", lambda x, _p, _s, fn: fn(x))

    # Aliased single tensor (model.output and model.output_0 point to SAME object) -> stitched & both keys updated
    ok = _Stub(emit_two_distinct=False)
    ok._run_over_patches("model", {"tile": 4, "overlap": 0})
    assert ok._resolved["model.output"] is ok._resolved["model.output_0"]
    np.testing.assert_allclose(ok._resolved["model.output"], np.full((1, 3, 4, 4), 2.0, dtype=np.float32))

    # Two distinct tensors -> still refused with ZERO FALLBACK
    bad = _Stub(emit_two_distinct=True)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        bad._run_over_patches("model", {"tile": 4, "overlap": 0})


def test_5_pre_loop_skips_absent_optional_media_both_branches():
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler

    topo = {
        "components": {
            "text_encoder": {"inputs": {"input_ids": "global.input_ids"}},
            "vae_encoder": {"inputs": {"sample": "global.image"}},
        },
        "connections": [],
    }
    classes = [TritonIterativeProcessHandler]
    if _HAS_TORCH:
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler
        classes.append(IterativeProcessHandler)

    for cls in classes:
        ran = []
        h = cls.__new__(cls)
        h.ctx = SimpleNamespace(
            pkg=SimpleNamespace(topology=topo),
            variable_resolver=SimpleNamespace(resolved={"global.input_ids": [1, 2]}), persistent_mode=True,
        )
        h._encode_told_images = lambda _c: False
        h._positive_text_facts = lambda _c: (None, None, None)
        h._output_extractor = None
        h._execute_component = lambda c, p, e: ran.append(c)

        # Without global.image: text_encoder runs, vae_encoder is skipped
        h._execute_pre_loop(["text_encoder", "vae_encoder"], do_cfg=False)
        assert ran == ["text_encoder"]

        # With global.image supplied: BOTH text_encoder and vae_encoder run
        ran.clear()
        h.ctx.variable_resolver.resolved["global.image"] = np.ones((1, 3, 8, 8), dtype=np.float32)
        h._execute_pre_loop(["text_encoder", "vae_encoder"], do_cfg=False)
        assert ran == ["text_encoder", "vae_encoder"]


def test_1b_two_images_n2_keeps_batch_1_and_matches_creator_rows(monkeypatch):
    """QA #3910 proof: -n 2 runs two batch-1 passes; image k gets row k of the creator's randn((2, 4, 8, 8))."""
    SPEC = {"global.latents": {"resolver": {"method": "allocate", "init": "randn", "dtype": "float32",
            "shape_source": {"axis_0": "runtime.batch_size", "axis_1": "4", "axis_2": "8", "axis_3": "8"}}}}

    class _Host(np.ndarray):
        @classmethod
        def from_numpy(cls, a):
            return np.asarray(a).view(cls)

    def _run_one(branch: str, idx: int) -> np.ndarray:
        if branch == "pytorch":
            from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as H
            from neurobrix.pytorch import run_stream as rs
            mode = "compiled"
        else:
            from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as H
            import nbxtensor.random as rs
            import neurobrix.triton.core.runtime.resolution.variable_resolver as tv
            monkeypatch.setattr(tv, "run_stream", SimpleNamespace(normal=lambda shape, dt: _Host.from_numpy(rs.next_normal(shape))), raising=False)
            mode = "triton"
        rs.set_run_seed(42)
        vr = VariableResolver(SPEC, {}, None, {}, {}, device="cpu", mode=mode)
        vr.set("global.num_images", 2)
        vr.set("global.batch_image_index", idx)
        h = H.__new__(H)
        h.ctx = SimpleNamespace(variable_resolver=vr, modules={}, pkg=SimpleNamespace(topology={"flow": {}}, defaults={}), primary_device="cpu")
        return np.asarray(h._resolve_loop_state("global.latents"))

    if _HAS_TORCH:
        lot = torch.randn((2, 4, 8, 8), generator=torch.Generator().manual_seed(42)).numpy()
        for i in (0, 1):
            got_pt = _run_one("pytorch", i)
            assert got_pt.shape == (1, 4, 8, 8)
            np.testing.assert_allclose(got_pt[0], lot[i], atol=1e-6)
    try:
        import nbxtensor.random as nbx_rs
    except ImportError:
        nbx_rs = None
    assert _HAS_TORCH or nbx_rs is not None
    if nbx_rs is not None:
        nbx_rs.set_run_seed(42)
        lot_tr = np.asarray(nbx_rs.next_normal((2, 4, 8, 8)))
        for i in (0, 1):
            got_tr = _run_one("triton", i)
            assert got_tr.shape == (1, 4, 8, 8)
            np.testing.assert_allclose(got_tr[0], lot_tr[i], atol=1e-6)


def test_6_kill_four_surviving_mutants(monkeypatch):
    from neurobrix.core.flow.iterative_steps import IterativeSteps
    from neurobrix.core.flow.transducer import _transducer_seconds_per_frame

    # Mutant 1: connections-only wiring (empty inputs dict) in _skips_absent_optional_media
    h = IterativeSteps.__new__(IterativeSteps)
    h.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={
            "components": {"vae_encoder": {}},
            "connections": [{"from": "global.image", "to": "vae_encoder.x"}],
        }),
        variable_resolver=SimpleNamespace(resolved={}),
    )
    assert h._skips_absent_optional_media("vae_encoder") is True

    # Mutant 2: all vs any when a component wires BOTH global.image and global.video and ONE is provided
    h2 = IterativeSteps.__new__(IterativeSteps)
    h2.ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={
            "components": {"enc": {"inputs": {"a": "global.image", "b": "global.video"}}},
            "connections": [],
        }),
        variable_resolver=SimpleNamespace(resolved={"global.video": np.zeros((1,))}),
    )
    assert h2._skips_absent_optional_media("enc") is False

    # Mutant 3: BOTH aliased output keys updated with stitched tensor (distinct from un-stitched tile output)
    class _StitchStub(ForwardPassSteps):
        def __init__(self):
            self._resolved = {"global.image": np.ones((1, 3, 2, 2), dtype=np.float32)}
            self.ctx = SimpleNamespace(
                variable_resolver=SimpleNamespace(resolved=self._resolved),
                pkg=SimpleNamespace(topology={"components": {"model": {"inputs": {"x": "global.image"}}}}),
            )
        _is_tensor = staticmethod(lambda v: isinstance(v, np.ndarray))
        _host = staticmethod(lambda v: np.asarray(v, dtype=np.float32))
        _like = staticmethod(lambda a, _r: np.asarray(a, dtype=np.float32))
        def _execute_component(self, comp_name, _p, _e):
            out = np.full((1, 3, 2, 2), 5.0, dtype=np.float32)
            self._resolved[f"{comp_name}.output_0"] = out
            self._resolved[f"{comp_name}.output"] = out

    monkeypatch.setattr("neurobrix.core.module.vision.input_processor.find_upscale_input_variable", lambda _t: "global.image")
    monkeypatch.setattr("neurobrix.core.runtime.output_dispatch.container_upscale_factor", lambda _p: 1)
    monkeypatch.setattr("neurobrix.core.module.vision.upscale_patches.run_over_patches", lambda x, _p, _s, fn: fn(x) + 10.0)
    st = _StitchStub()
    st._run_over_patches("model", {"tile": 2, "overlap": 0})
    np.testing.assert_allclose(st._resolved["model.output"], 15.0)
    np.testing.assert_allclose(st._resolved["model.output_0"], 15.0)

    # Mutant 4: _transducer_seconds_per_frame without word_timestamps block returns None
    assert _transducer_seconds_per_frame(SimpleNamespace(pkg=SimpleNamespace(defaults={}))) is None
