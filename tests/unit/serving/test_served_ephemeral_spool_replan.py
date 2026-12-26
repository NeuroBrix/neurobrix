"""Card #3968: FlowBindings caches resolved symbol/shape bindings while ephemeral HTTP spool
files exist so serving/request_plan._outgrows never re-opens a deleted spool file from a
previous request; and non-LM components of VLM/omni flows do not inherit the LM's seq_len."""
from __future__ import annotations

import importlib
import json
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix import branch_door
from neurobrix.serving import request_plan


def _write_wav(path: Path, n_samples: int, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)
    return path


def _make_tts_container(root: Path) -> tuple[dict, dict]:
    """Minimal next_token_diffusion / voice-cloning container whose speaker encoder reads
    `global.reference_audio` via next_token_shapes / sound_shapes."""
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    defaults = {"max_tokens": 128, "prompt_margin": 64}
    (root / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    # Component graph with dynamic seq_len bound by reference_audio length
    lm_graph = {
        "component_name": "lm",
        "symbolic_context": {
            "symbols": {
                "s0": {"name": "batch", "trace_value": 1, "source": "input::input_ids::dim_0"},
                "s1": {"name": "seq_len", "trace_value": 64, "source": "input::input_ids::dim_1"},
            }
        },
        "tensors": {
            "t0": {"input_name": "input_ids", "shape": [1, 64], "symbolic_shape": ["s0", "s1"], "dtype": "int64"},
        },
        "ops": {},
        "execution_order": [],
    }
    spk_graph = {
        "component_name": "speaker_enc",
        "symbolic_context": {
            "symbols": {
                "s0": {"name": "batch", "trace_value": 1, "source": "input::audio::dim_0"},
                "s1": {"name": "seq_len", "trace_value": 100, "source": "input::audio::dim_1"},
            }
        },
        "tensors": {
            "t0": {"input_name": "audio", "shape": [1, 100], "symbolic_shape": ["s0", "s1"], "dtype": "float32"},
        },
        "ops": {},
        "execution_order": [],
    }
    for name, g in (("lm", lm_graph), ("speaker_enc", spk_graph)):
        cdir = root / "components" / name
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "graph.json").write_text(json.dumps(g), encoding="utf-8")

    topology = {
        "flow": {
            "type": "next_token_diffusion",
            "generation": {"lm_component": "lm", "head_component": None},
        },
        "components": {"lm": {}, "speaker_enc": {}},
        "connections": [],
    }
    return topology, defaults


def _branches():
    out = ["triton"]
    try:
        import torch  # noqa: F401
        out.insert(0, "pytorch")
    except ImportError:
        pass
    return out


@pytest.mark.parametrize("branch", _branches())
def test_ephemeral_spool_reference_audio_deleted_before_second_request(tmp_path, monkeypatch, branch):
    """Two successive HTTP requests with ephemeral spool_1 (deleted via shutil.rmtree after
    request 1) and spool_2:
      (a) spool_2 <= spool_1 -> input_config_of returns None without FileNotFoundError;
      (b) spool_2 >  spool_1 -> _outgrows returns True and returns asked without FileNotFoundError."""
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    fb_mod = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    FlowBindings = fb_mod.FlowBindings
    InputConfig = prof_mod.InputConfig

    cache_path = tmp_path / "container"
    topology, defaults = _make_tts_container(cache_path)

    # Stub next_token_shapes to read the actual WAV file on disk (like speaker_voices.py does),
    # raising FileNotFoundError if the ephemeral spool file was deleted!
    from neurobrix.core.runtime import heard_sounds, spoken_lengths

    disk_reads = []

    def fake_next_token_shapes(topo, cpath, comp, graph_fn, voice):
        if comp != "speaker_enc":
            return {}
        ref = (voice or {}).get("global.reference_audio")
        if not ref:
            return {}
        p = Path(ref)
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {ref}")
        disk_reads.append(str(p))
        with wave.open(str(p), "rb") as wf:
            nframes = wf.getnframes()
        return {"audio": (1, nframes)}

    monkeypatch.setattr(spoken_lengths, "next_token_shapes", fake_next_token_shapes)
    monkeypatch.setattr(spoken_lengths, "spoken_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(spoken_lengths, "token_codec_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(spoken_lengths, "spoken_frames", lambda *a, **kw: {})
    monkeypatch.setattr("neurobrix.core.runtime.prompt_rows.spliced_vectors", lambda *a, **kw: {})
    monkeypatch.setattr("neurobrix.core.runtime.heard_sounds.sound_shapes", lambda *a, **kw: {})
    monkeypatch.setattr("neurobrix.core.runtime.prompt_length.run_prompt_tokens", lambda *a, **kw: 32)

    # Load-time plan (no reference_audio)
    base_flow = FlowBindings(topology, cache_path, "fake-tts")
    base_plan = InputConfig(batch_size=1, seq_len=64, decode_tokens=128, flow=base_flow)

    # Request 1: spool_1 with 400 samples (> trace_value=100) -> triggers replan
    spool_1 = tmp_path / "spool_1"
    wav_1 = _write_wav(spool_1 / "0" / "reference_audio.wav", 400)
    plan_1 = request_plan.input_config_of(
        {"prompt": "hello", "reference_audio": str(wav_1), "max_tokens": 128},
        base_plan, defaults, topology, cache_path, decode_session=True,
    )
    assert plan_1 is not None, "Request 1 with 400-sample reference_audio must trigger replan"
    assert str(wav_1) in disk_reads

    # Simulate routes.py finally: shutil.rmtree(spool_1) at the end of Request 1!
    shutil.rmtree(spool_1)
    assert not wav_1.exists()
    disk_reads.clear()

    # Case (a): Request 2 with spool_2 <= spool_1 (300 samples) -> keeps plan_1, returns None, no FileNotFoundError
    spool_2a = tmp_path / "spool_2a"
    wav_2a = _write_wav(spool_2a / "0" / "reference_audio.wav", 300)
    res_2a = request_plan.input_config_of(
        {"prompt": "hello again", "reference_audio": str(wav_2a), "max_tokens": 128},
        plan_1, defaults, topology, cache_path, decode_session=True,
    )
    assert res_2a is None, "shorter spool_2 must reuse plan_1 without replanning"
    assert str(wav_1) not in disk_reads, "must never re-read deleted spool_1"
    assert str(wav_2a) in disk_reads

    # Case (b): Request 2 with spool_2 > spool_1 (800 samples) -> _outgrows True, returns asked, no FileNotFoundError
    spool_2b = tmp_path / "spool_2b"
    wav_2b = _write_wav(spool_2b / "0" / "reference_audio.wav", 800)
    res_2b = request_plan.input_config_of(
        {"prompt": "hello longer", "reference_audio": str(wav_2b), "max_tokens": 128},
        plan_1, defaults, topology, cache_path, decode_session=True,
    )
    assert res_2b is not None, "longer spool_2 (800 > 400) must trigger replan"
    assert str(wav_1) not in disk_reads, "must never re-read deleted spool_1"
    assert str(wav_2b) in disk_reads

    # Verify deleting spool_2b also leaves res_2b reusable without FileNotFoundError
    shutil.rmtree(spool_2b)
    spool_3 = tmp_path / "spool_3"
    wav_3 = _write_wav(spool_3 / "0" / "reference_audio.wav", 700)
    res_3 = request_plan.input_config_of(
        {"prompt": "hello 3", "reference_audio": str(wav_3), "max_tokens": 128},
        res_2b, defaults, topology, cache_path, decode_session=True,
    )
    assert res_3 is None


@pytest.mark.parametrize("branch", _branches())
def test_vlm_omni_non_lm_components_keep_build_extents_when_lm_seq_len_grows(tmp_path, monkeypatch, branch):
    """ORCH 30098 (Ming-Lite-Omni-1.5 image_vae 512x512 latent) & ORCH 30106 (MiniCPM-o-4_5 apm
    audio encoder): setting input_config.seq_len for the LM prompt in a VLM/omni flow must NOT
    overwrite seq_len symbols of image_vae or idle audio encoder apm, and must NOT cause
    spurious _outgrows replans."""
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    fb_mod = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    FlowBindings = fb_mod.FlowBindings
    ActivationProfiler = prof_mod.ActivationProfiler
    InputConfig = prof_mod.InputConfig

    cache_path = tmp_path / "omni"
    (cache_path / "runtime").mkdir(parents=True, exist_ok=True)
    defaults = {"height": 512, "width": 512, "max_tokens": None, "prompt_margin": 128}
    (cache_path / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    graphs = {
        "model.model": {
            "component_name": "model.model",
            "symbolic_context": {"symbols": {
                "s1": {"name": "seq_len", "trace_value": 53, "source": "input::inputs_embeds::dim_1"},
            }},
            "tensors": {}, "ops": {}, "execution_order": [],
        },
        "image_vae": {
            "component_name": "image_vae",
            "symbolic_context": {"symbols": {
                "s1": {"name": "seq_len", "trace_value": 22, "source": "input::sample::dim_2"},
                "s2": {"name": "seq_len", "trace_value": 26, "source": "input::sample::dim_3"},
            }},
            "tensors": {}, "ops": {}, "execution_order": [],
        },
        "apm": {
            "component_name": "apm",
            "symbolic_context": {"symbols": {
                "s1": {"name": "seq_len", "trace_value": 312, "source": "input::input_features::dim_2"},
                "s3": {"name": "seq_len", "trace_value": 156, "source": "input::attention_mask::dim_2"},
            }},
            "tensors": {}, "ops": {}, "execution_order": [],
        },
    }
    for name, g in graphs.items():
        cdir = cache_path / "components" / name
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "graph.json").write_text(json.dumps(g), encoding="utf-8")

    topology = {
        "flow": {
            "type": "vlm",
            "generation": {"lm_component": "model.model", "head_component": None},
            "vlm": {"vision_component": "vision", "audio_component": "apm"},
            "image_gen": {"components": {"vae": "image_vae"}},
        },
        "components": {"model.model": {}, "image_vae": {}, "apm": {}},
        "connections": [],
    }

    monkeypatch.setattr("neurobrix.core.runtime.spoken_lengths.next_token_shapes", lambda *a, **kw: {})
    monkeypatch.setattr("neurobrix.core.runtime.spoken_lengths.spoken_shapes", lambda *a, **kw: {})
    monkeypatch.setattr("neurobrix.core.runtime.spoken_lengths.token_codec_shapes", lambda *a, **kw: {})
    monkeypatch.setattr("neurobrix.core.runtime.spoken_lengths.spoken_frames", lambda *a, **kw: {})
    monkeypatch.setattr("neurobrix.core.runtime.prompt_rows.spliced_vectors", lambda *a, **kw: {})
    monkeypatch.setattr("neurobrix.core.runtime.heard_sounds.sound_shapes", lambda *a, **kw: {})

    flow_load = FlowBindings(topology, cache_path, "fake-omni")
    planned = InputConfig(batch_size=1, height=512, width=512, seq_len=None, flow=flow_load)

    flow_req = FlowBindings(topology, cache_path, "fake-omni")
    asked = InputConfig(batch_size=1, height=512, width=512, seq_len=512, flow=flow_req)

    # LM receives the request's seq_len=512
    assert ActivationProfiler(graphs["model.model"]).build_symbol_map(asked, placement_floor=True) == {"s1": 512}
    # image_vae keeps its latent build extents (22, 26), NEVER 512x512!
    assert ActivationProfiler(graphs["image_vae"]).build_symbol_map(asked, placement_floor=True) == {"s1": 22, "s2": 26}
    # idle audio encoder apm keeps its valid build extents (312, 156), NEVER (512, 512)!
    assert ActivationProfiler(graphs["apm"]).build_symbol_map(asked, placement_floor=True) == {"s1": 312, "s3": 156}

    # On non-LM components alone (image_vae + apm), _outgrows must be False!
    non_lm_topo = {**topology, "components": {"image_vae": {}, "apm": {}}}
    assert request_plan._outgrows(asked, planned, non_lm_topo) is False


@pytest.mark.parametrize("branch", _branches())
def test_grew_kv_warms_flow_bindings_before_spool_deletion(tmp_path, monkeypatch, branch):
    """When grew_kv short-circuits _outgrows in _spoken_config, _warm_flow_bindings still
    populates FlowBindings caches while spool_1 exists so a second request after rmtree(spool_1)
    never re-opens spool_1."""
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    fb_mod = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    FlowBindings = fb_mod.FlowBindings
    InputConfig = prof_mod.InputConfig

    cache_path = tmp_path / "vlm_audio"
    (cache_path / "runtime").mkdir(parents=True, exist_ok=True)
    defaults = {"max_tokens": None, "prompt_margin": 64, "lm_config": {"max_position_embeddings": 8192}}
    (cache_path / "runtime" / "defaults.json").write_text(json.dumps(defaults), encoding="utf-8")

    lm_graph = {
        "component_name": "lm",
        "symbolic_context": {"symbols": {"s1": {"name": "seq_len", "trace_value": 64, "source": "input::x::dim_1"}}},
        "tensors": {"t0": {"input_name": "x", "shape": [1, 64], "symbolic_shape": ["s1"], "dtype": "float16"}},
        "ops": {}, "execution_order": [],
    }
    aud_graph = {
        "component_name": "aud",
        "symbolic_context": {"symbols": {"s1": {"name": "seq_len", "trace_value": 100, "source": "input::audio::dim_1"}}},
        "tensors": {"t0": {"input_name": "audio", "shape": [1, 100], "symbolic_shape": ["s1"], "dtype": "float32"}},
        "ops": {}, "execution_order": [],
    }
    for name, g in (("lm", lm_graph), ("aud", aud_graph)):
        cdir = cache_path / "components" / name
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "graph.json").write_text(json.dumps(g), encoding="utf-8")

    topology = {
        "flow": {"type": "audio_llm", "generation": {"lm_component": "lm", "head_component": None}},
        "components": {"lm": {}, "aud": {}},
        "connections": [],
    }

    from neurobrix.core.runtime import heard_sounds, spoken_lengths, prompt_rows

    def fake_sound_shapes(topo, cpath, comp, graph_fn, heard, voice):
        if comp != "aud" or not heard:
            return {}
        p = Path(heard[0])
        if not p.exists():
            raise FileNotFoundError(f"Audio file not found: {p}")
        with wave.open(str(p), "rb") as wf:
            return {"audio": (1, wf.getnframes())}

    def fake_spoken_shapes(topo, cpath, comp, graph_fn, asked, decode_tokens, prefill, media_cache=None):
        ref = (asked or {}).get("global.audio_path")
        if comp != "aud" or not ref:
            return {}
        if not Path(ref).exists():
            raise FileNotFoundError(f"Audio file not found: {ref}")
        return {}

    def fake_spliced(topo, cpath, comp, graph_fn, visuals, heard, voice):
        if comp != "aud" or not heard:
            return {}
        if not Path(heard[0]).exists():
            raise FileNotFoundError(f"Audio file not found: {heard[0]}")
        return {}

    def fake_born(topo, cpath, dag, voice):
        return {}

    monkeypatch.setattr(heard_sounds, "sound_shapes", fake_sound_shapes)
    monkeypatch.setattr(spoken_lengths, "spoken_shapes", fake_spoken_shapes)
    monkeypatch.setattr(spoken_lengths, "next_token_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(spoken_lengths, "token_codec_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(spoken_lengths, "spoken_frames", fake_born)
    monkeypatch.setattr(heard_sounds, "sound_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(prompt_rows, "spliced_vectors", fake_spliced)

    base_plan = InputConfig(batch_size=1, seq_len=64, decode_tokens=None, flow=FlowBindings(topology, cache_path, "fake-aud"))
    spool_1 = tmp_path / "spool_grew_1"
    wav_1 = _write_wav(spool_1 / "0" / "audio.wav", 300)
    read_1 = FlowBindings(topology, cache_path, "fake-aud", sound_path=str(wav_1))

    # max_cache_len=64, max_tokens=192 -> grew_kv=True short-circuits _outgrows!
    plan_1 = request_plan.input_config_of(
        {request_plan.READ: (read_1, 40), "max_tokens": 192},
        base_plan, defaults, topology, cache_path, decode_session=True, max_cache_len=64,
    )
    assert plan_1 is not None and plan_1.decode_tokens == 192

    # Delete spool_1 before Request 2!
    shutil.rmtree(spool_1)
    assert not wav_1.exists()

    # Request 2 with spool_2 (250 <= 300) and larger max_cache_len=4096: hits _outgrows, never re-reads spool_1!
    spool_2 = tmp_path / "spool_grew_2"
    wav_2 = _write_wav(spool_2 / "0" / "audio.wav", 250)
    read_2 = FlowBindings(topology, cache_path, "fake-aud", sound_path=str(wav_2))
    res_2 = request_plan.input_config_of(
        {request_plan.READ: (read_2, 40), "max_tokens": 192},
        plan_1, defaults, topology, cache_path, decode_session=True, max_cache_len=4096,
    )
    assert res_2 is None


@pytest.mark.parametrize("branch", _branches())
def test_flow_bindings_spoken_media_cache_survives_new_lengths_after_spool_delete(tmp_path, monkeypatch, branch):
    """QA #3968 Du 1 & Du 2: (1) FlowBindings caches media-derived facts (spoken_media) so calling
    overrides() with a NEW (decode_tokens, prefill) after spool deletion never re-opens the deleted
    reference_audio file; (2) changing decode_tokens or prefill produces updated shapes (kills
    _spoken key mutants); (3) born_lengths is cached (kills _born mutant)."""
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    fb_mod = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    FlowBindings = fb_mod.FlowBindings
    InputConfig = prof_mod.InputConfig
    from neurobrix.core.runtime import spoken_lengths

    cache_path = tmp_path / "cfm_container"
    (cache_path / "runtime").mkdir(parents=True)
    (cache_path / "runtime" / "defaults.json").write_text(json.dumps({"max_tokens": 128, "prompt_margin": 32}), encoding="utf-8")

    lm_graph = {
        "component_name": "lm",
        "symbolic_context": {"symbols": {"s1": {"name": "seq_len", "trace_value": 64, "source": "input::x::dim_1"}}},
        "tensors": {"t0": {"input_name": "x", "shape": [1, 64], "symbolic_shape": ["s1"], "dtype": "float16"}},
        "ops": {}, "execution_order": [],
    }
    enc_graph = {
        "component_name": "flow_enc",
        "symbolic_context": {"symbols": {
            "s1": {"name": "seq_len", "trace_value": 10, "source": "input::token::dim_1"},
            "s2": {"name": "mel_len", "trace_value": 20, "source": "input::prompt_feat::dim_1"},
        }},
        "tensors": {
            "t0": {"input_name": "token", "shape": [1, 10], "symbolic_shape": ["s1"], "dtype": "int64"},
            "t1": {"input_name": "prompt_feat", "shape": [1, 20, 80], "symbolic_shape": ["s2"], "dtype": "float32"},
        },
        "ops": {}, "execution_order": [],
    }
    for name, g in (("lm", lm_graph), ("flow_enc", enc_graph)):
        cdir = cache_path / "components" / name
        cdir.mkdir(parents=True)
        (cdir / "graph.json").write_text(json.dumps(g), encoding="utf-8")

    topology = {
        "flow": {
            "type": "tts_llm",
            "generation": {"lm_component": "lm", "head_component": None},
            "speech": {"components": {"flow_encoder": "flow_enc"}, "max_new_token": 100},
        },
        "components": {"lm": {}, "flow_enc": {}},
        "connections": [],
    }

    spool = tmp_path / "ephemeral_ref"
    wav = _write_wav(spool / "ref.wav", 8000)

    prompt_reads = {"n": 0}
    def fake_prompt(s):
        if s.media_cache is not None and "prompt" in s.media_cache:
            return s.media_cache["prompt"]
        p = Path(s.voice["global.reference_audio"])
        if not p.exists():
            raise FileNotFoundError(f"Deleted spool file reopened: {p}")
        prompt_reads["n"] += 1
        res = (15, 30)
        if s.media_cache is not None:
            s.media_cache["prompt"] = res
        return res

    born_calls = {"n": 0}
    def fake_born(topo, cpath, dag, voice):
        born_calls["n"] += 1
        return {}

    from neurobrix.core.runtime import heard_sounds as _hs
    monkeypatch.setattr(_hs, "sound_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(spoken_lengths, "_prompt", fake_prompt)
    monkeypatch.setattr(spoken_lengths, "spoken_frames", fake_born)

    fb = FlowBindings(topology, cache_path, "fake-cfm", voice={"global.reference_audio": str(wav)})
    cfg1 = InputConfig(batch_size=1, seq_len=64, decode_tokens=50, flow=fb)
    ov1 = fb.overrides(enc_graph, cfg1)
    assert ov1["s1"] == 15 + 50 and ov1["s2"] == 30
    assert prompt_reads["n"] == 1

    # Delete spool directory completely, then change ONLY decode_tokens (50 -> 200) keeping seq_len=64 identical!
    shutil.rmtree(spool)
    assert not wav.exists()
    cfg2 = InputConfig(batch_size=1, seq_len=64, decode_tokens=200, flow=fb)
    ov2 = fb.overrides(enc_graph, cfg2)
    assert ov2["s1"] == 15 + 200 and ov2["s2"] == 30  # reflects new decode_tokens at same seq_len, never reopened disk!
    assert prompt_reads["n"] == 1

    # Verify prefill sensitivity (kills _spoken key without prefill mutant)
    sp_calls = []
    orig_ss = spoken_lengths.spoken_shapes
    def spy_ss(topo, cpath, comp, gfn, asked, dec, pref):
        sp_calls.append((comp, dec, pref))
        return orig_ss(topo, cpath, comp, gfn, asked, dec, pref)
    monkeypatch.setattr(spoken_lengths, "spoken_shapes", spy_ss)
    fb.overrides(enc_graph, InputConfig(batch_size=1, seq_len=256, decode_tokens=200, flow=fb))
    assert ("flow_enc", 200, 256) in sp_calls

    # Verify _born is cached (kills _born not cached mutant)
    b_before = born_calls["n"]
    fb.born_lengths(enc_graph)
    fb.born_lengths(enc_graph)
    assert born_calls["n"] == b_before


@pytest.mark.parametrize("branch", _branches())
def test_outgrows_warms_later_component_before_spool_delete(tmp_path, monkeypatch, branch):
    """QA #3968 Du 2 & Du 3: kills early-return mutant in _outgrows when component 0 grows before
    component 1 (which reads an ephemeral spool file) is visited."""
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    fb_mod = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    FlowBindings = fb_mod.FlowBindings
    InputConfig = prof_mod.InputConfig
    from neurobrix.core.runtime import heard_sounds, spoken_lengths, prompt_rows

    cache_path = tmp_path / "two_comp"
    topology, defaults = _make_tts_container(cache_path)

    def fake_nt(topo, cpath, comp, gfn, voice):
        ref = (voice or {}).get("global.reference_audio")
        if comp != "speaker_enc" or not ref:
            return {}
        if not Path(ref).exists():
            raise FileNotFoundError(f"Reopened deleted spool: {ref}")
        with wave.open(str(ref), "rb") as wf:
            return {"audio": (1, wf.getnframes())}

    monkeypatch.setattr(spoken_lengths, "next_token_shapes", fake_nt)
    monkeypatch.setattr(spoken_lengths, "spoken_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(spoken_lengths, "token_codec_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(spoken_lengths, "spoken_frames", lambda *a, **kw: {})
    monkeypatch.setattr(heard_sounds, "sound_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(prompt_rows, "spliced_vectors", lambda *a, **kw: {})

    # planned has lm seq_len=64; asked grows lm (component 0) to seq_len=128 AND has spool ref on speaker_enc (component 1)
    planned = InputConfig(batch_size=1, seq_len=64, flow=FlowBindings(topology, cache_path, "m"))
    spool = tmp_path / "sp_outgrows"
    wav = _write_wav(spool / "v.wav", 400)
    asked = InputConfig(batch_size=1, seq_len=128, flow=FlowBindings(topology, cache_path, "m", voice={"global.reference_audio": str(wav)}))

    assert request_plan._outgrows(asked, planned, topology) is True
    shutil.rmtree(spool)
    assert not wav.exists()
    # Now component 1 (speaker_enc) must be cached and NOT raise FileNotFoundError
    prof = prof_mod.ActivationProfiler(asked.flow.graph("speaker_enc"))
    bound = prof.build_symbol_map(asked, placement_floor=True)
    assert bound["s1"] == 400


@pytest.mark.parametrize("branch", _branches())
def test_image_gen_latent_and_vlm_scoring_head_rows(tmp_path, branch):
    """QA #3968 Dus 4, 5, 6: (1) flow.image_gen denoiser/vae bind latent h//scale, w//scale from requested
    height/width instead of build trace_value 22x26; (2) scoring=True on a VLM flow lets lm_head inherit
    input_config.seq_len per head_rows docstring, while scoring=False keeps 1."""
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    fb_mod = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    FlowBindings = fb_mod.FlowBindings
    InputConfig = prof_mod.InputConfig

    denoiser_dag = {
        "component_name": "image_denoiser",
        "symbolic_context": {"symbols": {
            "s0": {"name": "batch", "trace_value": 3, "source": "input::hidden_states::dim_0"},
            "s1": {"name": "seq_len", "trace_value": 22, "source": "input::hidden_states::dim_2"},
            "s2": {"name": "seq_len", "trace_value": 26, "source": "input::hidden_states::dim_3"},
            "s5": {"name": "seq_len", "trace_value": 29, "source": "input::encoder_hidden_states::dim_1"},
        }},
        "tensors": {
            "t0": {"input_name": "hidden_states", "shape": [3, 16, 22, 26], "symbolic_shape": ["s0", 16, "s1", "s2"], "dtype": "float16"},
            "t1": {"input_name": "encoder_hidden_states", "shape": [3, 29, 1024], "symbolic_shape": ["s0", "s5", 1024], "dtype": "float16"},
        },
        "ops": {}, "execution_order": [],
    }
    head_dag = {
        "component_name": "model.lm_head",
        "symbolic_context": {"symbols": {
            "s0": {"name": "batch", "trace_value": 1, "source": "input::input::dim_0"},
            "s1": {"name": "seq_len", "trace_value": 53, "source": "input::input::dim_1"},
        }},
        "tensors": {"t0": {"input_name": "input", "shape": [1, 53, 2560], "symbolic_shape": ["s0", "s1", 2560], "dtype": "float16"}},
        "ops": {}, "execution_order": [],
    }
    topology = {
        "flow": {
            "type": "vlm",
            "vlm": {"vision_component": "vision", "lm_component": "model.model", "head_component": "model.lm_head"},
            "generation": {"lm_component": "model.model", "head_component": "model.lm_head"},
            "image_gen": {
                "components": {"denoiser": "image_denoiser", "vae": "image_vae"},
                "height": 512, "width": 512, "vae": {"vae_scale_factor": 8},
            },
        },
        "components": {"model.model": {}, "model.lm_head": {}, "image_denoiser": {}, "image_vae": {}},
        "connections": [],
    }

    fb = FlowBindings(topology, None, "fake-omni")

    # Image gen at requested 1024x768 -> latent 128x96 (not 22x26, and s5 stays at trace_value 29, not LM seq_len 512)
    cfg_img = InputConfig(batch_size=1, height=1024, width=768, seq_len=512, flow=fb)
    ov_den = fb.overrides(denoiser_dag, cfg_img)
    assert ov_den["s1"] == 128 and ov_den["s2"] == 96 and ov_den["s5"] == 29

    # VLM head with scoring=False -> 1; scoring=True -> not pinned to trace_value 53 (binds input_config.seq_len=200)
    cfg_norm = InputConfig(batch_size=1, seq_len=200, scoring=False, flow=fb)
    assert prof_mod.ActivationProfiler(head_dag).build_symbol_map(cfg_norm, placement_floor=True)["s1"] == 1
    cfg_score = InputConfig(batch_size=1, seq_len=200, scoring=True, flow=fb)
    assert prof_mod.ActivationProfiler(head_dag).build_symbol_map(cfg_score, placement_floor=True)["s1"] == 200


@pytest.mark.parametrize("branch", _branches())
def test_real_spoken_prompt_vc_cache_and_freeze_media_kill_all_mutants(tmp_path, monkeypatch, branch):
    """QA #4003: tests real spoken_lengths._prompt cache, VOICE_CONVERSION voice_conversion_codes cache,
    use_media_cache propagation from FlowBindings, and FlowBindings.freeze_media without stubbing _prompt."""
    import numpy as np
    branch_door.choose("compiled" if branch == "pytorch" else "triton")
    fb_mod = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings")
    prof_mod = importlib.import_module(f"neurobrix.{branch}.prism.profiler")
    FlowBindings = fb_mod.FlowBindings
    InputConfig = prof_mod.InputConfig
    from neurobrix.core.runtime import heard_sounds, spoken_lengths
    from neurobrix.core.flow import speech_ref_dsp

    cache_path = tmp_path / "real_prompt_cfm"
    (cache_path / "runtime").mkdir(parents=True)
    (cache_path / "runtime" / "defaults.json").write_text(json.dumps({"max_tokens": 128, "prompt_margin": 32}), encoding="utf-8")

    lm_graph = {
        "component_name": "lm",
        "symbolic_context": {"symbols": {"s1": {"name": "seq_len", "trace_value": 64, "source": "input::x::dim_1"}}},
        "tensors": {"t0": {"input_name": "x", "shape": [1, 64], "symbolic_shape": ["s1"], "dtype": "float16"}},
        "ops": {}, "execution_order": [],
    }
    enc_graph = {
        "component_name": "flow_enc",
        "symbolic_context": {"symbols": {
            "s1": {"name": "seq_len", "trace_value": 10, "source": "input::token::dim_1"},
            "s2": {"name": "mel_len", "trace_value": 20, "source": "input::prompt_feat::dim_1"},
        }},
        "tensors": {
            "t0": {"input_name": "token", "shape": [1, 10], "symbolic_shape": ["s1"], "dtype": "int64"},
            "t1": {"input_name": "prompt_feat", "shape": [1, 20, 80], "symbolic_shape": ["s2"], "dtype": "float32"},
        },
        "ops": {}, "execution_order": [],
    }
    for name, g in (("lm", lm_graph), ("flow_enc", enc_graph)):
        cdir = cache_path / "components" / name
        cdir.mkdir(parents=True)
        (cdir / "graph.json").write_text(json.dumps(g), encoding="utf-8")

    topology = {
        "flow": {
            "type": "tts_llm",
            "generation": {"lm_component": "lm", "head_component": None},
            "speech": {"components": {"flow_encoder": "flow_enc"}, "max_new_token": 100},
        },
        "components": {"lm": {}, "flow_enc": {}},
        "connections": [],
    }

    spool = tmp_path / "spool_real_prompt"
    wav = _write_wav(spool / "ref.wav", 8000)

    class _FakeRefVoice:
        def __init__(self, path, topo, cpath):
            if not Path(path).exists():
                raise FileNotFoundError(f"Deleted spool reopened by ReferenceVoice: {path}")
        def joined_tokens(self, parts):
            return np.zeros((1, 17), np.int64)
        def fitted_mel(self, codes):
            return np.zeros((33, 80), np.float32), codes

    monkeypatch.setattr(speech_ref_dsp, "ReferenceVoice", _FakeRefVoice)
    monkeypatch.setattr(heard_sounds, "code_counts", lambda *a, **kw: [17])
    monkeypatch.setattr(heard_sounds, "sound_shapes", lambda *a, **kw: {})
    monkeypatch.setattr(spoken_lengths, "spoken_frames", lambda *a, **kw: {})

    # 1) freeze_media() warms real _prompt cache before spool deletion
    fb = FlowBindings(topology, cache_path, "fake-cfm", voice={"global.reference_audio": str(wav)})
    fb.freeze_media(InputConfig(batch_size=1, seq_len=64, decode_tokens=40, flow=fb))
    shutil.rmtree(spool)
    assert not wav.exists()
    ov = fb.overrides(enc_graph, InputConfig(batch_size=1, seq_len=64, decode_tokens=150, flow=fb))
    assert ov["s1"] == 17 + 150 and ov["s2"] == 33

    # 2) VOICE_CONVERSION caches voice_conversion_codes across spool deletion
    vc_spool = tmp_path / "spool_vc"
    vc_wav = _write_wav(vc_spool / "src.wav", 8000)
    vc_topo = {
        "flow": {
            "type": "voice_conversion",
            "speech": {"components": {"flow_encoder": "flow_enc", "speech_tokenizer": "lm"}},
        },
        "components": {"lm": {}, "flow_enc": {}},
        "connections": [],
    }
    def fake_codes_said_again(topo, gfn, heard):
        if not Path(heard).exists():
            raise FileNotFoundError(f"Deleted VC spool reopened: {heard}")
        return 42

    monkeypatch.setattr(heard_sounds, "codes_said_again", fake_codes_said_again)
    vc_cache = {"prompt": (17, 33)}
    with spoken_lengths.use_media_cache(vc_cache):
        res1 = spoken_lengths.spoken_shapes(
            vc_topo, cache_path, "flow_enc", lambda c: enc_graph,
            {"global.audio_path": str(vc_wav), "global.reference_audio": str(wav)}, 50, 64,
        )
    assert vc_cache.get("voice_conversion_codes") == 42
    shutil.rmtree(vc_spool)
    assert not vc_wav.exists()
    with spoken_lengths.use_media_cache(vc_cache):
        res2 = spoken_lengths.spoken_shapes(
            vc_topo, cache_path, "flow_enc", lambda c: enc_graph,
            {"global.audio_path": str(vc_wav), "global.reference_audio": str(wav)}, 99, 64,
        )
    assert res1 == res2 and res2["token"][1] == 17 + 42
