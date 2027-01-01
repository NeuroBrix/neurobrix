"""Unit tests for #4299 Point C + Garde-fous 1 & 2:
- General last-reader release of dead resolved tensors in iterative_process (PyTorch & Triton)
- PurgedResolvedValueError on any read after purge (including InputResolver.resolve_source_chain)
- Static AST audit: zero .get("global.image") / .get("global.last_image") after pre_loop
- Serve mode (persistent_mode=True) bit-for-bit isolation across consecutive requests
  (with image A -> without image -> with image B -> with image A).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from neurobrix.core.flow.residency import (
    PurgeGuardedResolved,
    PurgedResolvedValueError,
)
from neurobrix.core.runtime.resolution.input_resolver import InputResolver
from neurobrix.core.runtime.resolution.variable_resolver import VariableResolver


# ---------------------------------------------------------------------------
# Helpers: branch tensor constructors & minimal real container fixtures
# ---------------------------------------------------------------------------

class _CpuTritonTensor:
    """CPU-only tensor shim matching nbxtensor.Tensor interface for GPU-less Triton unit tests."""
    @classmethod
    def from_numpy(cls, arr):
        return cls(arr)

    def __init__(self, arr: np.ndarray):
        self._arr = np.ascontiguousarray(arr, dtype=np.float32)
        self.shape = self._arr.shape
        self.ndim = self._arr.ndim
        self.dtype = self._arr.dtype
        self.device = SimpleNamespace(kind="cpu", index=None)
    def dim(self):
        return self._arr.ndim
    def is_floating_point(self):
        return False
    def to(self, *args, **kwargs):
        return _CpuTritonTensor(self._arr.copy())
    def float(self):
        return self
    def numpy(self):
        return self._arr.copy()
    def permute(self, *axes):
        return _CpuTritonTensor(self._arr.transpose(*axes))
    def contiguous(self):
        return self
    def clone(self):
        return _CpuTritonTensor(self._arr.copy())
    def __mul__(self, other):
        val = other._arr if isinstance(other, _CpuTritonTensor) else other
        return _CpuTritonTensor(self._arr * val)
    def __add__(self, other):
        val = other._arr if isinstance(other, _CpuTritonTensor) else other
        return _CpuTritonTensor(self._arr + val)
    def __rmul__(self, other):
        return self.__mul__(other)


def _make_tensor(branch: str, arr: np.ndarray):
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        pytest.importorskip("neurobrix.pytorch")
        return torch.from_numpy(arr32)
    return _CpuTritonTensor(arr32)


def _to_np(branch: str, t: Any) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return t
    if branch == "pytorch":
        return t.detach().float().cpu().numpy()
    return t.float().numpy()


def _handler_cls(branch: str):
    if branch == "pytorch":
        pytest.importorskip("torch")
        pytest.importorskip("neurobrix.pytorch")
        from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler
        return IterativeProcessHandler
    from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler
    return TritonIterativeProcessHandler


class _FakeDriver:
    """Minimal deterministic scheduler driver working identically on PyTorch and Triton tensors."""

    def __init__(self, branch: str, num_steps: int = 2):
        self.branch = branch
        self.latents_dtype = "float32"
        self.shift_frames_pointer = None
        self.init_noise_sigma = 1.0
        self.timesteps = [1000.0, 500.0][:num_steps]
        self.solver = SimpleNamespace(
            num_train_timesteps=1000,
            sigmas=np.array([1.0, 0.5], dtype=np.float32),
            _index=0,
            facts={"_class_name": "FlowMatchEulerDiscreteScheduler"},
        )
        self.batch_slice = None

    def set_timesteps(self, num_steps: int, image_seq_len=None, frames=None):
        self.timesteps = [float(1000 - i * 500) for i in range(num_steps)]
        self.solver._index = 0

    def set_begin_index(self, idx: int = 0):
        pass

    def scale_model_input(self, state, timestep=None):
        return state

    def step(self, model_output, state):
        self.solver._index += 1
        return state + model_output


def _build_container(tmp_path: Path, *, style: str) -> tuple[Path, dict]:
    cache = tmp_path / f"container_{style}"
    for comp in ("vae_encoder", "text_encoder", "transformer", "vae"):
        (cache / "components" / comp).mkdir(parents=True, exist_ok=True)

    topology = {
        "flow": {
            "type": "iterative_process",
            "pre_loop": ["vae_encoder", "text_encoder"],
            "loop": {
                "driver": "scheduler",
                "components": ["transformer"],
                "state_variable": "global.latents",
            },
            "post_loop": ["vae"],
        },
        "components": {
            "vae_encoder": {"inputs": {"sample": "global.image"}},
            "text_encoder": {"inputs": {"input_ids": "global.input_ids"}},
            "transformer": {
                "inputs": {
                    "hidden_states": "global.latents",
                    "encoder_hidden_states": "text_encoder.output_0",
                }
            },
            "vae": {"inputs": {"latents": "global.latents"}},
        },
        "connections": [
            {"from": "global.image", "to": "vae_encoder.sample"},
            {"from": "global.input_ids", "to": "text_encoder.input_ids"},
            {"from": "global.latents", "to": "transformer.hidden_states"},
            {"from": "text_encoder.output_0", "to": "transformer.encoder_hidden_states"},
            {"from": "global.latents", "to": "vae.latents"},
        ],
    }
    (cache / "topology.json").write_text(json.dumps(topology), encoding="utf-8")

    if style == "state_video_mask":
        trans_cfg = {
            "latent_packing": None,
            "i2v_latent_conditioning": {
                "style": "state_video_mask",
                "condition_component": "vae_encoder",
                "channel_dim": 1,
                "cond_frame_indices": [0],
                "mask_channels": 1,
                "image_required": False,
                "restore_latents": False,
            }
        }
    else:
        trans_cfg = {
            "latent_packing": None,
            "i2v_latent_conditioning": {
                "style": "opensora_mask_video",
                "condition_component": "vae_encoder",
                "channel_dim": 1,
                "cond_frame_indices": [0, -1],
                "mask_channels": 1,
                "image_required": False,
                "restore_latents": True,
            },
        }

    trans_cfg.update({
        "timestep_dtype": "float32",
        "timestep_scale": 1.0,
        "timestep_convention": "identity",
        "output_sign": 1,
        "cfg_formula": "uncond_plus_scale_diff",
        "guidance_schedule": "constant",
    })
    (cache / "components" / "transformer" / "profile.json").write_text(
        json.dumps({"config": trans_cfg}), encoding="utf-8"
    )
    (cache / "components" / "vae_encoder" / "profile.json").write_text(
        json.dumps({"config": {"scaling_factor": 1.0}}), encoding="utf-8"
    )
    (cache / "components" / "text_encoder" / "profile.json").write_text(
        json.dumps({"config": {}}), encoding="utf-8"
    )
    (cache / "components" / "vae" / "profile.json").write_text(
        json.dumps({"config": {"scaling_applied_by": "graph", "latent_channels": 4, "scaling_factor": 1.0, "shift_factor": 0.0, "latents_mean": None, "latents_std": None}}), encoding="utf-8"
    )
    return cache, topology


def _make_handler(
    branch: str,
    cache: Path,
    topology: dict,
    *,
    persistent_mode: bool = False,
    snapshots: Optional[Dict[str, Dict[str, Any]]] = None,
    release_calls: Optional[List[int]] = None,
    monkeypatch=None,
):
    """Build a real IterativeProcessHandler / TritonIterativeProcessHandler with lightweight component runners."""
    HandlerCls = _handler_cls(branch)
    driver = _FakeDriver(branch, num_steps=1)
    vr = VariableResolver(
        variables_contract={
            "global.latents": {
                "resolver": {
                    "method": "allocate",
                    "init": "zeros",
                    "dtype": "float32",
                    "shape_source": {"axis_0": 1, "axis_1": 4, "axis_2": 2, "axis_3": 4, "axis_4": 4},
                }
            }
        },
        runtime_defaults={"num_inference_steps": 1, "guidance_scale": 1.0, "height": 32, "width": 32, "boundary_ratio": None},
        cache_path=cache,
        modules={"scheduler": driver},
        loop_state={},
        device="cpu",
        mode="compiled" if branch == "pytorch" else "triton",
    )
    pkg = SimpleNamespace(
        topology=topology,
        cache_path=cache,
        manifest={"model_name": "synthetic_i2v_test"},
        defaults={"num_inference_steps": 1, "guidance_scale": 1.0, "height": 32, "width": 32, "boundary_ratio": None},
        variables={},
    )
    executors = {
        "vae_encoder": SimpleNamespace(_dag={"inputs": ["input::sample"], "tensors": {}}),
        "text_encoder": SimpleNamespace(_dag={"inputs": ["input::input_ids"], "tensors": {}}),
        "transformer": SimpleNamespace(_dag={"inputs": ["input::hidden_states", "input::encoder_hidden_states"], "tensors": {}}),
        "vae": SimpleNamespace(_dag={"inputs": ["input::latents"], "tensors": {}}),
    }
    ctx = SimpleNamespace(
        pkg=pkg,
        variable_resolver=vr,
        modules={"scheduler": driver},
        executors=executors,
        plan=SimpleNamespace(loading_mode="lazy", transient_components=set(), strategy="single_gpu", components={}),
        primary_device="cpu",
        persistent_mode=persistent_mode,
        binned_request=None,
        loop_id="main",
    )
    handler = HandlerCls(ctx, lambda *a, **k: None, lambda comp, out: out, unload_weights_fn=lambda comp: None)
    handler._cfg_engine = None
    handler._output_extractor = None

    # No-op preprocessing & component weight unload; track memory release calls
    handler._preprocess_inputs = lambda: None
    handler._positive_text_facts = lambda comp: (None, None, None)
    if branch == "triton":
        handler._resolve_as_nbx = lambda key: handler.ctx.variable_resolver.get(key)
        if monkeypatch is not None:
            import neurobrix.triton.i2v_conditioning as _tr_i2v
            monkeypatch.setattr(_tr_i2v, "apply", lambda s, c, dim: _CpuTritonTensor(np.concatenate([_to_np("triton", s), _to_np("triton", c)], axis=dim)))
    handler._unload_component = lambda comp_name, force=False: None
    if release_calls is not None:
        handler._release_flow_memory = lambda: release_calls.append(1)

    def _run_comp(comp_name: str, phase: str = "loop", step: Any = None):
        res = handler.ctx.variable_resolver.resolved
        if snapshots is not None:
            key = f"{comp_name}_step_0" if comp_name == "transformer" and f"{comp_name}_step_0" not in snapshots else comp_name
            snapshots[key] = {
                "live_keys": set(dict.keys(res)),
                "purged": dict(res._purged_at) if isinstance(res, PurgeGuardedResolved) else {},
                "stage": res.stage if isinstance(res, PurgeGuardedResolved) else None,
                "request_has_image": bool(getattr(handler, "_request_has_image", False)),
                "i2v_condition_attr": getattr(handler, "_i2v_condition", None) is not None,
                "image_latents_attr": getattr(handler, "_image_latents", None) is not None,
            }

        if comp_name == "vae_encoder":
            img = res["global.image"]
            img_np = _to_np(branch, img)
            mean_val = float(img_np.mean())
            if getattr(handler, "_told_by_images")() is not None:
                out_np = np.full((1, 1, 4, 4, 4), mean_val, dtype=np.float32)
            else:
                out_np = np.full((1, 4, 2, 4, 4), mean_val, dtype=np.float32)
            out_t = _make_tensor(branch, out_np)
            handler.ctx.variable_resolver.set("vae_encoder.output_0", out_t)
            handler.ctx.variable_resolver.set("vae_encoder.output", out_t)
            handler.ctx.variable_resolver.set("vae_encoder.T_intermediate", _make_tensor(branch, np.ones((1, 4), dtype=np.float32)))
        elif comp_name == "text_encoder":
            ids = res["global.input_ids"]
            ids_np = _to_np(branch, ids)
            out_t = _make_tensor(branch, np.full((1, 4, 8), float(ids_np.mean()), dtype=np.float32))
            handler.ctx.variable_resolver.set("text_encoder.output_0", out_t)
        elif comp_name == "transformer":
            st = res["global.latents"]
            txt = res["text_encoder.output_0"]
            st_np = _to_np(branch, st)
            txt_bias = float(_to_np(branch, txt).mean())
            cond_bias = 0.0
            if isinstance(res, PurgeGuardedResolved) and res.has_live("global.i2v_condition"):
                cond_bias = float(_to_np(branch, res["global.i2v_condition"]).mean())
            elif not isinstance(res, PurgeGuardedResolved) and "global.i2v_condition" in res:
                cond_bias = float(_to_np(branch, res["global.i2v_condition"]).mean())
            elif getattr(handler, "_image_latents", None):
                cond_bias = sum(float(_to_np(branch, v).mean()) for v in handler._image_latents.values())
            out_shape = (st_np.shape[0], 4, *st_np.shape[2:]) if st_np.ndim == 5 else st_np.shape
            delta = np.full(out_shape, 0.25 * txt_bias + 0.5 * cond_bias, dtype=np.float32)
            handler.ctx.variable_resolver.set("transformer.output_0", _make_tensor(branch, delta))
        elif comp_name == "vae":
            lat = res["global.latents"]
            lat_np = _to_np(branch, lat)
            handler.ctx.variable_resolver.set("vae.output_0", _make_tensor(branch, lat_np * 2.0 + 1.0))

    handler._execute_component = _run_comp
    return handler


# ---------------------------------------------------------------------------
# 1. Point C: state_video_mask / wan + RenderCheckpoint active (both branches)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_iterative_flow_state_video_mask_releases_dead_tensors_at_last_reader(branch, tmp_path, monkeypatch):
    cache, topology = _build_container(tmp_path, style="state_video_mask")
    snapshots: Dict[str, Dict[str, Any]] = {}
    release_calls: List[int] = []
    handler = _make_handler(branch, cache, topology, snapshots=snapshots, release_calls=release_calls, monkeypatch=monkeypatch)

    # Enable RenderCheckpoint to prove SHA-256 of global.image is captured before purge
    monkeypatch.setenv("NBX_RENDER_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("NBX_RENDER_CHECKPOINT_EVERY", "1")

    def _fake_join(components, build_fn):
        vr = handler.ctx.variable_resolver
        lat = vr.resolved.get("vae_encoder.output_0")
        if lat is not None:
            cond = _make_tensor(branch, _to_np(branch, lat) * 3.0)
            handler._i2v_condition = cond
            handler._i2v_channel_dim = 1
            vr.set("global.i2v_condition", cond)

    handler._join_image_condition = _fake_join

    vr = handler.ctx.variable_resolver
    img_np = np.full((1, 3, 4, 32, 32), 0.75, dtype=np.float32)
    vr.set("global.image", _make_tensor(branch, img_np))
    vr.set("global.last_image", _make_tensor(branch, img_np * 0.5))
    vr.set("global.input_ids", _make_tensor(branch, np.array([[1, 2, 3, 4]], dtype=np.float32)))
    vr.set("global.num_inference_steps", 1)
    vr.set("global.latents", _make_tensor(branch, np.full((1, 4, 2, 4, 4), 1.0, dtype=np.float32)))

    alloc_calls: List[str] = []
    orig_resolve_single = vr._resolve_single
    def _spy_resolve_single(name, spec):
        alloc_calls.append(name)
        return orig_resolve_single(name, spec)
    vr._resolve_single = _spy_resolve_single

    out = handler.execute()

    # 1) At text_encoder (after vae_encoder): global.image and global.last_image are GONE
    te_snap = snapshots["text_encoder"]
    assert "global.image" not in te_snap["live_keys"]
    assert "global.last_image" not in te_snap["live_keys"]
    assert te_snap["purged"].get("global.image") == "pre_loop:vae_encoder"
    assert te_snap["purged"].get("global.last_image") == "pre_loop:vae_encoder"

    # 2) At transformer step 0 (after loop_init): NO vae_encoder.* tensors; i2v_condition & text_encoder.* ARE live
    tr_snap = snapshots["transformer_step_0"]
    assert not any(k.startswith("vae_encoder.") for k in tr_snap["live_keys"])
    assert tr_snap["purged"].get("vae_encoder.output_0") == "loop_init"
    assert tr_snap["purged"].get("vae_encoder.output") == "loop_init"
    assert tr_snap["purged"].get("vae_encoder.T_intermediate") == "loop_init"
    assert "global.i2v_condition" in tr_snap["live_keys"]
    assert "text_encoder.output_0" in tr_snap["live_keys"]
    assert tr_snap["request_has_image"] is True

    # 3) At vae (post_loop): NO text_encoder.* and NO global.i2v_condition; loop attrs cleared
    vae_snap = snapshots["vae"]
    assert not any(k.startswith("text_encoder.") for k in vae_snap["live_keys"])
    assert "global.i2v_condition" not in vae_snap["live_keys"]
    assert vae_snap["i2v_condition_attr"] is False
    assert "global.latents" in vae_snap["live_keys"]

    # 4) Output intact, plain dict restored, no spurious re-allocation, memory released
    assert type(vr.resolved) is dict
    assert "vae.output_0" in out
    assert alloc_calls == [], f"resolve_all() must not re-allocate contract keys, got {alloc_calls}"
    assert len(release_calls) >= 3

    # 5) Verify _resolve_step_video_guidance sees is_i2v=True via _request_has_image even when global.image is purged
    handler._request_has_image = True
    guarded = PurgeGuardedResolved({"global.guidance_type": "adaptive_projected"}, stage="loop:transformer")
    guarded.purge("global.image", "pre_loop:vae_encoder")
    vr.resolved = guarded
    seen_is_i2v: List[bool] = []
    import neurobrix.core.guidance_cascade as gc_mod
    def _spy_vg(*args, **kwargs):
        seen_is_i2v.append(bool(kwargs.get("is_i2v")))
        return {"type": "none"}
    monkeypatch.setattr(gc_mod, "resolve_projected_or_skipped_guidance", _spy_vg)
    handler._resolve_step_video_guidance(
        {"guidances": {"adaptive_projected": {}}}, vr, "euler", None, 0.5, 5.0, True, {}, "transformer", None, 1
    )
    assert seen_is_i2v == [True]
    vr.resolved = {}


# ---------------------------------------------------------------------------
# 2. Point C: opensora_mask_video (_encode_told_images + _restored_images)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_iterative_flow_opensora_mask_video_releases_dead_tensors(branch, tmp_path):
    cache, topology = _build_container(tmp_path, style="opensora_mask_video")
    snapshots: Dict[str, Dict[str, Any]] = {}
    handler = _make_handler(branch, cache, topology, snapshots=snapshots)

    handler._pack_loop_state = lambda state, state_key, components, prepare: state

    vr = handler.ctx.variable_resolver
    img0 = np.full((1, 3, 1, 32, 32), 0.4, dtype=np.float32)
    img1 = np.full((1, 3, 1, 32, 32), 0.8, dtype=np.float32)
    vr.set("global.image", _make_tensor(branch, img0))
    vr.set("global.last_image", _make_tensor(branch, img1))
    vr.set("global.input_ids", _make_tensor(branch, np.array([[1, 2, 3, 4]], dtype=np.float32)))
    vr.set("global.num_inference_steps", 1)
    vr.set("global.latents", _make_tensor(branch, np.full((1, 4, 2, 4, 4), 1.0, dtype=np.float32)))

    out = handler.execute()

    te_snap = snapshots["text_encoder"]
    assert "global.image" not in te_snap["live_keys"]
    assert "global.last_image" not in te_snap["live_keys"]
    assert te_snap["purged"].get("global.image") == "pre_loop:vae_encoder"
    assert te_snap["purged"].get("global.last_image") == "pre_loop:vae_encoder"

    tr_snap = snapshots["transformer_step_0"]
    assert not any(k.startswith("vae_encoder.") for k in tr_snap["live_keys"])
    assert tr_snap["image_latents_attr"] is True

    vae_snap = snapshots["vae"]
    assert not any(k.startswith("text_encoder.") for k in vae_snap["live_keys"])
    assert vae_snap["image_latents_attr"] is False
    assert "vae.output_0" in out


# ---------------------------------------------------------------------------
# 3. Garde-fou 1: PurgedResolvedValueError across ALL read paths & source chain
# ---------------------------------------------------------------------------

def test_purged_resolved_value_error_blocks_all_read_paths_and_source_chain():
    assert issubclass(PurgedResolvedValueError, LookupError)
    assert not issubclass(PurgedResolvedValueError, KeyError)
    assert not issubclass(PurgedResolvedValueError, RuntimeError)

    vr = VariableResolver(variables_contract={}, runtime_defaults={}, cache_path=None, modules={}, loop_state={}, device="cpu", mode="triton")
    guarded = PurgeGuardedResolved(
        {
            "global.image": np.zeros((1, 3, 4, 4), dtype=np.float32),
            "fallback_var": np.ones((1, 3, 4, 4), dtype=np.float32),
        },
        stage="pre_loop:vae_encoder",
    )
    vr.resolved = guarded
    assert guarded.purge("global.image", "pre_loop:vae_encoder") is True
    guarded.set_stage("loop:transformer")

    def _assert_named_err(exc: PurgedResolvedValueError):
        msg = str(exc)
        assert "global.image" in msg
        assert "loop:transformer" in msg
        assert "pre_loop:vae_encoder" in msg

    with pytest.raises(PurgedResolvedValueError) as e1:
        _ = guarded["global.image"]
    _assert_named_err(e1.value)

    with pytest.raises(PurgedResolvedValueError) as e2:
        _ = guarded.get("global.image", None)
    _assert_named_err(e2.value)

    with pytest.raises(PurgedResolvedValueError) as e3:
        _ = "global.image" in guarded
    _assert_named_err(e3.value)

    with pytest.raises(PurgedResolvedValueError) as e4:
        _ = vr.get("global.image", default=None)
    _assert_named_err(e4.value)

    ir = InputResolver(variable_resolver=vr, connections_index={}, topology={"connections": [], "components": {}}, loop_id="main")
    with pytest.raises(PurgedResolvedValueError) as e5:
        ir.resolve_source_chain(["global.image", "fallback_var"])
    _assert_named_err(e5.value)

    guarded.clear()
    with pytest.raises(PurgedResolvedValueError):
        _ = guarded.get("global.image")
    vr.set("global.image", np.ones((1, 3, 4, 4), dtype=np.float32))
    assert guarded.has_live("global.image")
    assert guarded.get("global.image") is not None


# ---------------------------------------------------------------------------
# 4. Garde-fou 1 (static AST audit): zero .get("global.image") / .get("global.last_image")
#    outside pre-purge preparation methods
# ---------------------------------------------------------------------------

def test_static_ast_audit_no_global_image_get_after_pre_loop():
    root = Path(__file__).resolve().parents[3]
    targets = [
        root / "src/neurobrix/core/flow/iterative_steps.py",
        root / "src/neurobrix/pytorch/core/flow/iterative_process.py",
        root / "src/neurobrix/triton/flow/iterative_process.py",
    ]
    allowed_methods = {"_prepare_run_overrides", "_init_masked_start"}
    violations: List[str] = []

    for path in targets:
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in allowed_methods:
                    continue
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "get"
                        and sub.args
                        and isinstance(sub.args[0], ast.Constant)
                        and sub.args[0].value in ("global.image", "global.last_image")
                    ):
                        violations.append(f"{path.name}:{sub.lineno} in {node.name} -> .get({sub.args[0].value!r})")
    assert violations == [], f"Forbidden .get(global.image/last_image) after pre_loop: {violations}"


# ---------------------------------------------------------------------------
# 5. Garde-fou 2: Serve mode (persistent_mode=True) bit-for-bit isolation
#    across (1) image A -> (2) text only -> (3) image B -> (4) image A
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_serve_mode_persistent_handler_isolates_consecutive_requests_bit_for_bit(branch, tmp_path, monkeypatch):
    cache, topology = _build_container(tmp_path, style="state_video_mask")

    def _attach_join(h):
        def _fake_join(components, build_fn):
            vr = h.ctx.variable_resolver
            lat = vr.resolved.get("vae_encoder.output_0")
            if lat is not None:
                cond = _make_tensor(branch, _to_np(branch, lat) * 3.0)
                h._i2v_condition = cond
                h._i2v_channel_dim = 1
                vr.set("global.i2v_condition", cond)
        h._join_image_condition = _fake_join

    warm_snaps: Dict[str, Dict[str, Any]] = {}
    warm_releases: List[int] = []
    warm = _make_handler(
        branch, cache, topology,
        persistent_mode=True, snapshots=warm_snaps, release_calls=warm_releases, monkeypatch=monkeypatch,
    )
    _attach_join(warm)

    img_a = np.full((1, 3, 4, 32, 32), 0.25, dtype=np.float32)
    img_b = np.full((1, 3, 4, 32, 32), 0.90, dtype=np.float32)
    base_lat = np.full((1, 4, 2, 4, 4), 1.0, dtype=np.float32)
    ids_base = np.array([[1, 2, 3, 4]], dtype=np.float32)

    requests = [
        ("image_A", img_a, ids_base * 1.0),
        ("text_only", None, ids_base * 2.0),
        ("image_B", img_b, ids_base * 3.0),
        ("image_A_again", img_a, ids_base * 1.0),
    ]

    for label, img_arr, ids_arr in requests:
        warm_snaps.clear()
        warm.ctx.variable_resolver.resolved = {}
        if img_arr is not None:
            warm.ctx.variable_resolver.set("global.image", _make_tensor(branch, img_arr))
        warm.ctx.variable_resolver.set("global.input_ids", _make_tensor(branch, ids_arr))
        warm.ctx.variable_resolver.set("global.num_inference_steps", 1)
        warm.ctx.variable_resolver.set("global.latents", _make_tensor(branch, base_lat))
        warm_out = warm.execute()

        if img_arr is not None:
            assert "global.image" not in warm_snaps["text_encoder"]["live_keys"]
            assert not any(k.startswith("vae_encoder.") for k in warm_snaps["transformer_step_0"]["live_keys"])
            assert warm_snaps["transformer_step_0"]["request_has_image"] is True
        else:
            assert warm_snaps["transformer_step_0"]["request_has_image"] is False
            assert "global.i2v_condition" not in warm_snaps["transformer_step_0"]["live_keys"]
        assert not any(k.startswith("text_encoder.") for k in warm_snaps["vae"]["live_keys"])

        fresh = _make_handler(branch, cache, topology, persistent_mode=False, monkeypatch=monkeypatch)
        _attach_join(fresh)
        if img_arr is not None:
            fresh.ctx.variable_resolver.set("global.image", _make_tensor(branch, img_arr))
        fresh.ctx.variable_resolver.set("global.input_ids", _make_tensor(branch, ids_arr))
        fresh.ctx.variable_resolver.set("global.num_inference_steps", 1)
        fresh.ctx.variable_resolver.set("global.latents", _make_tensor(branch, base_lat))
        fresh_out = fresh.execute()

        np.testing.assert_array_equal(
            _to_np(branch, warm_out["vae.output_0"]),
            _to_np(branch, fresh_out["vae.output_0"]),
            err_msg=f"Serve mode warm output diverged from fresh handler on request {label!r} ({branch})",
        )

    assert len(warm_releases) >= 4


# ---------------------------------------------------------------------------
# 6. QA-1: End-to-end execute() with latent_packing declared AND _masked_start_mode == "reference"
#    proving _finish_main_loop does NOT wipe _packing_info / _masked_start_mode before post_loop,
#    while execute() finally (_reset_request_state) DOES reset them at end of request (both branches).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_execute_end_to_end_preserves_packing_info_and_reference_mode_into_post_loop(branch, tmp_path, monkeypatch):
    cache, topology = _build_container(tmp_path, style="state_video_mask")
    # Declare real latent_packing (patch_size=2, packed_rank=3) on transformer (4D image reference mode)
    prof_path = cache / "components" / "transformer" / "profile.json"
    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    prof["config"].pop("i2v_latent_conditioning", None)
    prof["config"]["latent_packing"] = {
        "packed": True,
        "patch_size": 2,
        "packed_rank": 3,
        "pos_id_layout": "txt_ids_3ch_zero",
    }
    prof_path.write_text(json.dumps(prof), encoding="utf-8")
    (cache / "components" / "vae_encoder" / "profile.json").write_text(
        json.dumps({"config": {"scaling_applied_by": "graph", "latent_channels": 4, "scaling_factor": 1.0, "shift_factor": 0.0, "latents_mean": None, "latents_std": None}}),
        encoding="utf-8",
    )

    observed: Dict[str, Any] = {}
    handler = _make_handler(branch, cache, topology, persistent_mode=True, monkeypatch=monkeypatch)

    # Provide CPU-safe pack/unpack on triton shim (pytorch uses its real _pack_latents / _unpack_latents)
    if branch == "triton":
        def _tr_pack(latents, p):
            arr = _to_np("triton", latents)
            b, c, h, w = arr.shape
            arr = arr.reshape(b, c, h // p, p, w // p, p).transpose(0, 2, 4, 1, 3, 5).reshape(b, (h // p) * (w // p), c * p * p)
            return _CpuTritonTensor(arr)
        def _tr_unpack(latents, h, w, c, p):
            arr = _to_np("triton", latents)
            b = arr.shape[0]
            arr = arr.reshape(b, h // p, w // p, c, p, p).transpose(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)
            return _CpuTritonTensor(arr)
        handler._pack_latents = _tr_pack
        handler._unpack_latents = _tr_unpack
        import neurobrix.triton.flow.iterative_process as _tr_mod
        monkeypatch.setattr(_tr_mod, "Tensor", (_tr_mod.Tensor, _CpuTritonTensor))

    orig_run = handler._execute_component
    def _spy_run(comp_name: str, phase: str = "loop", step: Any = None):
        if comp_name == "vae_encoder":
            handler.ctx.variable_resolver.set("vae_encoder.output_0", _make_tensor(branch, np.ones((1, 4, 4, 4), dtype=np.float32)))
            return
        if comp_name == "transformer":
            st = handler.ctx.variable_resolver.resolved["global.latents"]
            observed["transformer_state_shape"] = tuple(st.shape)
            observed["transformer_packing_info"] = dict(handler._packing_info) if handler._packing_info else None
            # Output matches packed 3D shape
            handler.ctx.variable_resolver.set("transformer.output_0", _make_tensor(branch, np.zeros(st.shape, dtype=np.float32)))
            return
        if comp_name == "vae":
            st = handler.ctx.variable_resolver.resolved["global.latents"]
            observed["vae_state_shape"] = tuple(st.shape)
            observed["vae_packing_info"] = dict(handler._packing_info) if handler._packing_info else None
            observed["vae_masked_start_mode"] = handler._masked_start_mode
            handler.ctx.variable_resolver.set("vae.output_0", _make_tensor(branch, np.zeros((1, 3, 32, 32), dtype=np.float32)))
            return
        return orig_run(comp_name, phase, step)

    handler._execute_component = _spy_run
    # Simulate reference mode armed in _init_masked_start (without needing PIL disk files)
    def _arm_ref():
        handler._masked_start_mode = "reference"
        handler._masked_start_req_hw = (32, 32)
        handler._masked_start_mask = None
    handler._init_masked_start = _arm_ref
    handler._crop_reference_if_needed = lambda post_loop: observed.setdefault("crop_saw_mode", handler._masked_start_mode)

    vr = handler.ctx.variable_resolver
    vr.set("global.image", _make_tensor(branch, np.ones((1, 3, 32, 32), dtype=np.float32)))
    vr.set("global.input_ids", _make_tensor(branch, np.array([[1, 2, 3, 4]], dtype=np.float32)))
    vr.set("global.num_inference_steps", 1)
    vr.set("global.strength", 1.0)
    vr.set("global.latents", _make_tensor(branch, np.ones((1, 4, 4, 4), dtype=np.float32)))

    out = handler.execute()
    assert "vae.output_0" in out

    # Inside loop: packed 3D [1, (4/2)*(4/2), 4*2*2] = (1, 4, 16)
    assert observed["transformer_state_shape"] == (1, 4, 16)
    assert observed["transformer_packing_info"] is not None

    # Inside post_loop (AFTER _finish_main_loop): unpacked back to 4D (1, 4, 4, 4) and reference mode preserved!
    assert observed["vae_state_shape"] == (1, 4, 4, 4), (
        f"post_loop received non-unpacked latents {observed['vae_state_shape']} (_packing_info was wiped too early!)"
    )
    assert observed["vae_packing_info"] is not None
    assert observed["vae_masked_start_mode"] == "reference"

    # After execute() returns (finally: _reset_request_state): ALL per-request fields reset for serve mode!
    assert handler._packing_info is None
    assert handler._masked_start_mode is None
    assert handler._masked_start_req_hw is None
    assert handler._request_has_image is False
    assert handler._request_asked is None
    assert handler._i2v_condition is None
    assert handler._image_latents is None


# ---------------------------------------------------------------------------
# 7. QA-2: Mutant-killing test for _reset_request_state on aborted request in serve mode
#    (kills mutations removing _request_has_image, _i2v_condition, _image_latents resets)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_serve_mode_reset_request_state_clears_attrs_even_when_request_aborts_before_post_loop(branch, tmp_path, monkeypatch):
    cache, topology = _build_container(tmp_path, style="state_video_mask")
    warm = _make_handler(branch, cache, topology, persistent_mode=True, monkeypatch=monkeypatch)

    def _fake_join(components, build_fn):
        vr = warm.ctx.variable_resolver
        lat = vr.resolved.get("vae_encoder.output_0")
        if lat is not None:
            cond = _make_tensor(branch, _to_np(branch, lat) * 3.0)
            warm._i2v_condition = cond
            warm._i2v_channel_dim = 1
            warm._image_latents = {0: cond}
            vr.set("global.i2v_condition", cond)
    warm._join_image_condition = _fake_join

    # Request 1 aborts inside transformer (before post_loop runs _clear_loop_conditioning_attrs!)
    orig_run = warm._execute_component
    def _abort_in_loop(comp_name: str, phase: str = "loop", step: Any = None):
        if comp_name == "transformer":
            raise RuntimeError("simulated mid-loop abort")
        return orig_run(comp_name, phase, step)
    warm._execute_component = _abort_in_loop

    img_a = np.full((1, 3, 4, 32, 32), 0.5, dtype=np.float32)
    warm.ctx.variable_resolver.set("global.image", _make_tensor(branch, img_a))
    warm.ctx.variable_resolver.set("global.input_ids", _make_tensor(branch, np.array([[1, 2, 3, 4]], dtype=np.float32)))
    warm.ctx.variable_resolver.set("global.num_inference_steps", 1)
    warm.ctx.variable_resolver.set("global.latents", _make_tensor(branch, np.ones((1, 4, 2, 4, 4), dtype=np.float32)))

    with pytest.raises(RuntimeError, match="simulated mid-loop abort"):
        warm.execute()

    # execute() finally MUST have reset ALL per-request attributes even though post_loop never ran!
    assert warm._request_has_image is False
    assert warm._i2v_condition is None
    assert warm._image_latents is None
    assert warm._request_asked is None
    assert warm._packing_info is None
    assert warm._masked_start_mode is None
    assert type(warm.ctx.variable_resolver.resolved) is dict
