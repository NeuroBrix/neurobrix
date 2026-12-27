"""Multiple videos from one request (`-n` / `--num-images` on CLI, `n` on `/v1/videos/generations`), matching image generation.

Covers (#4090):
1. `config/families/video.yml` declares `--num-images` under `inputs.optional`, and `request_options.settle` keeps
   `num_images` and `batch_image_index` on a `video` model (never classifies them as `unread`).
2. Single shared predicate `_renders_multiple_outputs(family)` for `image` and `video` (not other families).
3. Cold CLI (`_prepare_cold_multi_seed` + `_save_cold_images`):
   - `-n 2 --seed 42` writes `<stem>_0.mp4`, `<stem>_1.mp4`, reuses slice 0 without re-executing it, shares seed 42;
   - `-n 2` without `--seed` with container `defaults["seed"]` shares that container seed and executes slice 0 once;
   - `-n 2` without `--seed` and `defaults["seed"] = None` fixes one clock seed before the first `_execute`, so slice 0
     is never recomputed twice and both slices share that clock seed;
   - `image` family unchanged.
4. Warm CLI (`_run_warm_images`):
   - loops `0..n-1` for `video` (and `image`) with `<stem>_0.mp4`, `<stem>_1.mp4`, shared seed (request > container > clock).
5. HTTP route `/v1/videos/generations`:
   - `n=2` returns `data` with 2 `b64_json` entries (`mime_type: "video/mp4"`), video 0 matches `n=1`, video 1 differs;
   - `n=2` without `seed` uses container `defaults["seed"]` before clock;
   - `response_format: "mp4"` with `n > 1` is refused before any execution with 400 naming `response_format`;
   - `response_format: "mp4"` with `n=1` returns raw mp4 bytes.
6. Shared-seed noise slicing (`IterativeSteps._resolve_loop_state`): slice 0 of `-n 2` is byte-identical to `-n 1` and
   slice 1 differs from slice 0.
"""
from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from neurobrix.cli.commands import run as cli_run
from neurobrix.core.runtime.request_options import Model, settle
from neurobrix.serving.openai_api import errors as api_errors, routes as api_routes


def _video_surface(tmp_path: Path, defaults=None) -> Model:
    return Model(
        name="demo-video",
        family="video",
        cache_path=tmp_path,
        topology={"flow": {"type": "iterative_process"}},
        defaults=defaults or {"num_frames": 9, "num_inference_steps": 4, "guidance_scale": 6.0, "fps": 16, "seed": 42},
    )


def test_video_family_yml_and_request_options_accept_num_images(tmp_path):
    yml_path = Path(cli_run.__file__).resolve().parents[2] / "config" / "families" / "video.yml"
    cfg = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    opt_flags = [entry["flag"] for entry in cfg["inputs"]["optional"] if isinstance(entry, dict) and "flag" in entry]
    assert "--num-images" in opt_flags

    settled = settle(
        _video_surface(tmp_path),
        {"prompt": "cats", "num_images": 2, "batch_image_index": 1, "seed": 42},
    )
    assert settled.mode == "t2v"
    assert "num_images" not in settled.unread
    assert "batch_image_index" not in settled.unread


def test_single_predicate_renders_multiple_outputs_covers_image_and_video_only():
    assert cli_run._renders_multiple_outputs("image") is True
    assert cli_run._renders_multiple_outputs("video") is True
    for other in ("llm", "audio", "stt", "upscaler", "vlm"):
        assert cli_run._renders_multiple_outputs(other) is False


@pytest.mark.parametrize("family, ext", [("video", ".mp4"), ("image", ".png")])
@pytest.mark.parametrize("seed_case", ["explicit", "container_default", "clock_none"])
def test_cold_multi_outputs_never_recomputes_slice0_and_shares_seed(monkeypatch, tmp_path, family, ext, seed_case):
    calls = []

    def fake_execute(executor, inputs, args):
        calls.append({
            "seed": inputs.get("global.seed"),
            "num_images": inputs.get("global.num_images"),
            "batch_image_index": inputs.get("global.batch_image_index", 0),
        })
        return {"slice": inputs.get("global.batch_image_index", 0), "seed": inputs.get("global.seed")}

    saved_calls = []

    def fake_save(outputs, out_path, fam, executor, pkg, mode=None, orig_hw=None):
        saved_calls.append((out_path, outputs))
        return out_path

    monkeypatch.setattr(cli_run, "_execute", fake_execute)

    if seed_case == "explicit":
        inputs = {"global.prompt": "p", "global.num_images": 2, "global.seed": 99}
        defaults = {"seed": 42}
    elif seed_case == "container_default":
        inputs = {"global.prompt": "p", "global.num_images": 2}
        defaults = {"seed": 42}
    else:
        inputs = {"global.prompt": "p", "global.num_images": 2}
        defaults = {"seed": None}

    args = SimpleNamespace(num_images=2)
    pkg = SimpleNamespace(defaults=defaults)
    out_file = str(tmp_path / f"clip{ext}")

    # Mirror cmd_run: fix shared seed before first _execute, run once, then _save_cold_images.
    cli_run._prepare_cold_multi_seed(args, family, pkg, inputs)
    first_out = fake_execute(None, inputs, args)
    cli_run._save_cold_images(args, first_out, None, pkg, family, "t2v", None, fake_save, out_file, inputs)

    # Slice 0 ran ONCE (total 2 executions for n=2, never 3).
    assert len(calls) == 2, f"expected 2 executions (slice 0 once + slice 1), got {calls}"
    assert calls[0]["batch_image_index"] == 0 and calls[1]["batch_image_index"] == 1
    assert calls[0]["seed"] is not None and calls[0]["seed"] == calls[1]["seed"]
    if seed_case == "explicit":
        assert calls[0]["seed"] == 99
    elif seed_case == "container_default":
        assert calls[0]["seed"] == 42

    assert [p for p, _ in saved_calls] == [str(tmp_path / f"clip_0{ext}"), str(tmp_path / f"clip_1{ext}")]
    assert saved_calls[0][1]["slice"] == 0 and saved_calls[1][1]["slice"] == 1


@pytest.mark.parametrize("family, ext", [("video", ".mp4"), ("image", ".png")])
@pytest.mark.parametrize("explicit_seed, defaults, expect_seed", [
    (77, {"seed": 42}, 77),
    (None, {"seed": 42}, 42),
    (None, {}, None),
])
def test_warm_multi_outputs_loops_with_shared_seed_and_numbered_paths(tmp_path, family, ext, explicit_seed, defaults, expect_seed):
    seen = []

    class _Client:
        def generate(self, prompt="", **kw):
            seen.append(dict(kw))
            return {"output_path": kw.get("output_path"), "timing": {"total_s": 0.1}}

    args = SimpleNamespace(prompt="cats", num_images=2)
    kwargs = {"seed": explicit_seed} if explicit_seed is not None else {}
    out_path = str(tmp_path / f"warm{ext}")
    res = cli_run._run_warm_images(_Client(), args, kwargs, out_path, family, defaults=defaults)
    assert res["output_path"] is None
    assert len(seen) == 2
    assert [c["batch_image_index"] for c in seen] == [0, 1]
    assert [c["num_images"] for c in seen] == [2, 2]
    assert seen[0]["seed"] == seen[1]["seed"] and seen[0]["seed"] is not None
    if expect_seed is not None:
        assert seen[0]["seed"] == expect_seed
    assert [Path(c["output_path"]).name for c in seen] == [f"warm_0{ext}", f"warm_1{ext}"]


def test_http_videos_generations_supports_n_and_refuses_mp4_when_n_gt_1(monkeypatch):
    calls = []

    def fake_binary(door, handler, route, mode, params, ext):
        calls.append(dict(params))
        return f"mp4:seed={params.get('seed')}:n={params.get('num_images')}:idx={params.get('batch_image_index', 0)}".encode("ascii")

    monkeypatch.setattr(api_routes, "_binary", fake_binary)
    monkeypatch.setattr(api_routes, "_model", lambda door, body: "demo-video")
    monkeypatch.setattr(api_routes, "_what_the_model_reads", lambda door, params: "t2v")
    monkeypatch.setattr(api_routes, "_check_the_part_of_the_video", lambda door, params: None)

    class _Served:
        family = "video"
        package = SimpleNamespace(defaults={"seed": 42})

    monkeypatch.setattr(api_routes, "Served", lambda engine: _Served())
    door = SimpleNamespace(daemon=SimpleNamespace(_engine=None))

    # 1. response_format="mp4" with n > 1 is refused BEFORE any execution, naming response_format.
    with pytest.raises(api_errors.ApiError) as exc_info:
        api_routes.videos_generations(door, None, {"model": "demo-video", "prompt": "cats", "n": 2, "response_format": "mp4"})
    assert exc_info.value.status == 400 and exc_info.value.param == "response_format"
    assert calls == [], "must refuse mp4 + n > 1 before executing anything"

    # 2. n=1 with response_format="mp4" still returns raw mp4 bytes.
    raw = api_routes.videos_generations(door, None, {"model": "demo-video", "prompt": "cats", "n": 1, "seed": 42, "response_format": "mp4"})
    assert raw == b"mp4:seed=42:n=None:idx=0"
    calls.clear()

    # 3. n=2 without explicit seed uses container default seed=42, returns 2 distinct b64_json videos.
    res_multi = api_routes.videos_generations(door, None, {"model": "demo-video", "prompt": "cats", "n": 2})
    assert len(res_multi["data"]) == 2
    assert all(item["mime_type"] == "video/mp4" for item in res_multi["data"])
    dec0 = base64.b64decode(res_multi["data"][0]["b64_json"])
    dec1 = base64.b64decode(res_multi["data"][1]["b64_json"])
    assert dec0 == b"mp4:seed=42:n=2:idx=0" and dec1 == b"mp4:seed=42:n=2:idx=1"
    assert dec0 != dec1
    assert [c["seed"] for c in calls] == [42, 42]
    assert [c["batch_image_index"] for c in calls] == [0, 1]


def test_resolve_loop_state_video_slice0_matches_n1_and_slice1_differs():
    """Shared-seed noise slicing for a 5D video latent [1, C, T, H, W]: slice 0 of n=2 == n=1, slice 1 differs."""
    from neurobrix.core.flow.iterative_steps import IterativeSteps

    def _draw(n: int, idx: int):
        rng = np.random.default_rng(42)
        base = rng.standard_normal((1, 4, 3, 4, 4)).astype(np.float32)
        resolved = {
            "global.latents": base,
            "global.seed": 42,
            "global.num_images": n,
            "global.batch_image_index": idx,
        }

        class _VR:
            def __init__(self, d):
                self.resolved = d

            def get(self, k, default=None):
                return self.resolved.get(k, default)

            def set(self, k, v):
                self.resolved[k] = v

        sched = SimpleNamespace(batch_slice=None)
        flow = SimpleNamespace(
            ctx=SimpleNamespace(
                pkg=SimpleNamespace(topology={}, defaults={"seed": 42}, manifest={"family": "video"}),
                variable_resolver=_VR(resolved),
                modules={"scheduler": sched},
            ),
            _draw_run_stream_like=lambda row_shape, like: rng.standard_normal(row_shape).astype(like.dtype),
        )
        return IterativeSteps._resolve_loop_state(flow, "global.latents"), sched.batch_slice

    v_single, bs_single = _draw(1, 0)
    v_0, bs_0 = _draw(2, 0)
    v_1, bs_1 = _draw(2, 1)
    assert v_single.shape == (1, 4, 3, 4, 4)
    assert np.array_equal(v_0, v_single), "film 0 of -n 2 must be byte-identical to -n 1"
    assert not np.array_equal(v_0, v_1), "film 1 of -n 2 must differ from film 0"
    assert bs_single is None and bs_0 == (2, 0) and bs_1 == (2, 1)



def test_warm_path_uses_real_served_engine_get_status_defaults_seed(monkeypatch, tmp_path):
    """Real InferenceEngine.get_status() exposes defaults and _try_warm_path forwards defaults[seed] to generate."""
    from neurobrix.serving.engine import InferenceEngine
    import neurobrix.serving.client as serving_client

    eng = object.__new__(InferenceEngine)
    eng.model_name = "demo-video"
    eng._one_name = "demo-video"
    eng.hardware_id = "gpu"
    eng._family = "video"
    eng._is_loaded = True
    eng.mode = "compiled"
    eng.max_context = None
    eng._warm_serving = True
    eng._plan = None
    eng._device = None
    eng._session = None
    eng._executor = None
    eng._pkg = SimpleNamespace(defaults={"seed": 42})

    real_status = eng.get_status()
    assert real_status["defaults"] == {"seed": 42}

    seen = []

    class _FakeClient:
        @staticmethod
        def is_running():
            return True

        @staticmethod
        def get_pid():
            return 1234

        def connect(self):
            pass

        def status(self):
            return real_status

        def generate(self, **kw):
            seen.append(dict(kw))
            return {"status": "ok", "output_path": kw.get("output_path")}

        def close(self):
            pass

    monkeypatch.setattr(serving_client, "DaemonClient", _FakeClient)
    out_file = str(tmp_path / "warm_real.mp4")
    args = SimpleNamespace(
        model="demo-video", prompt="cats", num_images=2, seed=None, output=out_file,
        ephemeral=False, turns=None, profile_kernels=None, explain_plan=False,
        compiled=True, sequential=False, triton=False, triton_sequential=False,
        hardware=None, set=None, steps=None, width=None, height=None, num_frames=None,
        fps=None, cfg=None, negative_prompt=None, input_image=None, last_image=None,
        video=None, video_at=None, video_frames=None, strength=None, mask=None,
        lora=None, lora_scale=None, reference_image=None, scheduler=None, flow_shift=None,
        guidance_type=None, apg_mode=None, stg_scale=None, stg_layers=None, step_spacing=None,
        motion_score=None, max_tokens=None, temperature=None, top_p=None, top_k=None,
        min_p=None, repetition_penalty=None, speaker=None, language=None, speed=None,
        reference_audio=None, reference_text=None, no_voice=False, exaggeration=None,
        tts_model=None, text_reading=None, split_pattern=None, tagger=None, phonemes=False,
        phonemes_only=False, word_timestamps=False, stream=False, audio=None, input=None,
        task=None, output_format=None, json=False, mode=None, image_guidance_scale=None,
        control_scale=None, pag_scale=None, tile_size=None, tile_overlap=None, pre_pad=None,
        patches_size=None, padding=None, pad_size=None, reference_guidance=None,
        translate_prompt=None, duration=None,
    )
    assert cli_run._try_warm_path(args) is True
    assert len(seen) == 2
    assert [c["seed"] for c in seen] == [42, 42]
    assert [c["num_images"] for c in seen] == [2, 2]
    assert [c["batch_image_index"] for c in seen] == [0, 1]


def test_cmd_run_cold_clock_seed_never_recomputes_slice0(monkeypatch, tmp_path):
    """Real cmd_run with -n 2 and no seed (defaults[seed]=None) fixes one clock seed before slice 0 and runs _execute twice."""
    import neurobrix.cli.engine_choice as engine_choice
    import neurobrix.core.runtime.loader as loader_mod
    import neurobrix.core.device_utils as device_utils

    calls = []
    saved = []

    def fake_execute(executor, inputs, args):
        calls.append({
            "seed": inputs.get("global.seed"),
            "num_images": inputs.get("global.num_images"),
            "batch_image_index": inputs.get("global.batch_image_index", 0),
        })
        return {"slice": inputs.get("global.batch_image_index", 0), "seed": inputs.get("global.seed")}

    def fake_save(outputs, out_path, fam, executor, pkg, mode=None, orig_hw=None):
        saved.append((out_path, outputs))
        return out_path

    pkg = SimpleNamespace(
        manifest={"model_name": "demo-video", "family": "video"},
        topology={"flow": {"family": "video"}, "components": {}},
        defaults={"seed": None},
        cache_path=tmp_path,
        graph=None,
    )
    planned = {
        "container": SimpleNamespace(cache_path=tmp_path, manifest=pkg.manifest, topology=pkg.topology, defaults=pkg.defaults),
        "manifest": pkg.manifest,
        "family": "video",
        "mode": "t2v",
        "cache_path": tmp_path,
        "hw_profile": SimpleNamespace(id="cpu", cpu=None, devices=[]),
        "cached_defaults": {"seed": None},
        "input_config": SimpleNamespace(height=240, width=416, num_frames=9, seq_len=None),
        "execution_plan": SimpleNamespace(strategy="single_gpu", device_count=1, components={}, total_memory_mb=0),
    }

    monkeypatch.setattr(cli_run, "_settle_before_any_work", lambda args: None)
    monkeypatch.setattr(cli_run, "_dispatch_served_or_guard_ephemeral", lambda args, turns: None)
    monkeypatch.setattr(cli_run, "find_model", lambda m: tmp_path / "demo.nbx")
    monkeypatch.setattr(engine_choice, "choose_engine", lambda args, log: "compiled")
    monkeypatch.setattr(engine_choice, "declare_for", lambda *a, **kw: None)
    monkeypatch.setattr(cli_run, "plan_container", lambda *a, **kw: planned)
    monkeypatch.setattr(cli_run, "_clip_num_frames_from_plan", lambda *a, **kw: 9)
    monkeypatch.setattr(cli_run.slow_consent, "gate_run_plan", lambda *a, **kw: None)
    monkeypatch.setattr(loader_mod, "NBXRuntimeLoader", lambda: SimpleNamespace(load=lambda p: pkg))
    monkeypatch.setattr(cli_run, "_create_executor", lambda *a, **kw: SimpleNamespace(mode="compiled"))
    monkeypatch.setattr(cli_run, "_apply_cold_yarn", lambda ex, *a, **kw: ex)
    monkeypatch.setattr(cli_run, "_execute", fake_execute)
    monkeypatch.setattr(cli_run, "growth_baseline", lambda *a, **kw: None)
    monkeypatch.setattr(cli_run, "compiled_sampler", lambda *a, **kw: None)
    monkeypatch.setattr(cli_run, "arm_replan", lambda *a, **kw: None)
    monkeypatch.setattr(cli_run, "_record_compiled_growth", lambda *a, **kw: None)
    monkeypatch.setattr(cli_run, "_branch_door", SimpleNamespace(module=lambda *a, **kw: SimpleNamespace(RuntimeExecutor=object, save_output=fake_save, device_peak=lambda s: 0.0)))
    monkeypatch.setattr(device_utils, "sync_plan", lambda plan: None)

    out_file = str(tmp_path / "cold_real.mp4")
    args = SimpleNamespace(
        model="demo-video", prompt="cats", num_images=2, seed=None, output=out_file,
        ephemeral=True, turns=None, profile_kernels=None, explain_plan=False,
        compiled=True, sequential=False, triton=False, triton_sequential=False,
        hardware=None, set=None, proof_card=None, json=False, accept_slow=False,
        certified_only=False, steps=4, width=416, height=240, num_frames=9, fps=16,
        cfg=None, negative_prompt=None, input_image=None, last_image=None,
        video=None, video_at=None, video_frames=None, strength=None, mask=None,
        lora=None, lora_scale=None, reference_image=None, scheduler=None, flow_shift=None,
        guidance_type=None, apg_mode=None, stg_scale=None, stg_layers=None, step_spacing=None,
        motion_score=None, max_tokens=None, temperature=None, top_p=None, top_k=None,
        min_p=None, repetition_penalty=None, speaker=None, language=None, speed=None,
        reference_audio=None, reference_text=None, no_voice=False, exaggeration=None,
        tts_model=None, text_reading=None, split_pattern=None, tagger=None, phonemes=False,
        phonemes_only=False, word_timestamps=False, stream=False, audio=None, input=None,
        task=None, output_format=None, mode=None, image_guidance_scale=None,
        control_scale=None, pag_scale=None, tile_size=None, tile_overlap=None, pre_pad=None,
        patches_size=None, padding=None, pad_size=None, reference_guidance=None,
        translate_prompt=None, duration=None,
    )
    cli_run.cmd_run(args)
    assert len(calls) == 2, f"slice 0 must not be recomputed; got {calls}"
    assert calls[0]["seed"] is not None
    assert calls[0]["seed"] == calls[1]["seed"]
    assert [c["batch_image_index"] for c in calls] == [0, 1]
    assert [p for p, _ in saved] == [str(tmp_path / "cold_real_0.mp4"), str(tmp_path / "cold_real_1.mp4")]
