"""The audio vectors a flow reads are those its creator reads: `length_output` of the stage names the output of its
graph that counts them (contract, amendment 28), null keeps them all. canary's creator cuts at that count (NeMo
`salm.py` L383-L384), parakeet's stops its greedy decode there (`rnnt_greedy_decoding.py` L2533). The count is never a
formula of the engine's. And the length an encoder is told is the front end's own valid count. Both branches, no card."""
import inspect
import re
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.shared_steps import AudioLLMSteps, RNNTSteps, valid_audio_length

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


def _stage(**facts):
    return {"component": "perception", "execution": "forward", **facts}


def test_the_count_is_the_output_the_stage_names():
    resolved = {"perception.output_1": np.array([7]), "perception.output_2": np.array([[5]])}
    assert valid_audio_length(_stage(length_output=1), resolved, 9) == 7
    assert valid_audio_length(_stage(length_output=2), resolved, 9) == 5
    assert valid_audio_length(_stage(length_output=1), resolved, 7) == 7
    assert valid_audio_length(_stage(length_output=None), resolved, 9) == 9


def test_a_stage_that_does_not_say_is_refused_by_name():
    with pytest.raises(ContractRefusal, match=r"stages\[perception\] has no 'length_output'"):
        valid_audio_length(_stage(), {}, 9)


def test_a_count_the_graph_did_not_give_is_refused():
    with pytest.raises(RuntimeError, match="as output 1, which its graph did not give"):
        valid_audio_length(_stage(length_output=1), {}, 9)


@pytest.mark.parametrize("count", [0, -1, 10])
def test_a_count_that_cannot_be_is_refused(count):
    with pytest.raises(RuntimeError, match=f"counts {count} valid audio vectors out of 9"):
        valid_audio_length(_stage(length_output=1), {"perception.output_1": np.array([count])}, 9)


def _flow(resolved, stages):
    f = AudioLLMSteps()
    f.ctx = SimpleNamespace(variable_resolver=SimpleNamespace(resolved=resolved))
    f._get_component_output = lambda c: resolved.get(f"{c}.output_0")
    return f._audio_vectors(stages)


def test_the_last_forward_stage_gives_the_vectors_cut():
    v = np.arange(24.).reshape(1, 6, 4)
    resolved = {"enc.output_0": np.zeros((1, 9, 4)), "perception.output_0": v, "perception.output_1": np.array([5])}
    got = _flow(resolved, [{"component": "enc"}, _stage(length_output=1)])
    assert np.array_equal(got, v[:, :5])


def test_a_flow_without_vectors_is_refused():
    with pytest.raises(RuntimeError, match="declares no forward stage"):
        _flow({}, [])
    with pytest.raises(RuntimeError, match="'perception', which gave no output"):
        _flow({}, [_stage(length_output=None)])


def _rnnt(stages, resolved):
    f = RNNTSteps()
    f.ctx = SimpleNamespace(variable_resolver=SimpleNamespace(resolved=resolved),
                            pkg=SimpleNamespace(topology={"flow": {"audio": {"stages": stages}}}))
    return f


def test_the_greedy_decode_walks_the_frames_the_encoder_counts():
    f = _rnnt([{"component": "decoder"}, {"component": "encoder", "length_output": 1}], {"encoder.output_1": np.array([11])})
    assert f._encoder_length(13) == 11
    with pytest.raises(RuntimeError, match="has no 'encoder' stage"):
        _rnnt([{"component": "decoder"}], {})._encoder_length(13)


@pytest.mark.parametrize("rel", ["pytorch/core/flow/rnnt.py", "triton/flow/rnnt.py"])
def test_each_rnnt_twin_asks_the_encoder_and_computes_no_length(rel):
    text = (SRC / rel).read_text(encoding="utf-8")
    assert re.search(r"T = self\._encoder_length\(int\(T_padded\)\)", text)
    assert "subsampling_factor" not in text and "sub_factor" not in text


# ---- several windows: each one cut at its own count, joined in order --------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("windows", [1, 3])
def test_each_window_is_cut_at_its_own_count(branch, windows, monkeypatch):
    from tests.unit.tokenizer_facts import runner
    resolved, runs, heard = {}, [], []
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.audio_llm as flow
        import neurobrix.pytorch.core.flow.audio_utils as front
        cls, wrap, unwrap, names = flow.AudioLLMEngine, torch.from_numpy, lambda t: t.numpy(), (
            "preprocess_audio_input", "postprocess_text_output")
        monkeypatch.setattr(cls, "_run_audio_ar_loop", lambda self, ar, vectors, d: (heard.append(vectors), ("lm", []))[1])
    else:
        import neurobrix.triton.audio_frontend as front
        import neurobrix.triton.flow.audio_llm as flow
        cls, wrap, unwrap, names = flow.TritonAudioLLMEngine, lambda a: a, lambda a: a, (
            "preprocess_audio_input_np", "postprocess_text_output_np")
        monkeypatch.setattr(flow, "nbxtensor", SimpleNamespace(cat=lambda parts, dim: np.concatenate(parts, axis=dim)))

        class Heard(Exception):
            pass

        def prompt(resolved, defaults, tok):
            raise Heard
        monkeypatch.setattr(flow, "resolve_audio_llm_prompt_ids", prompt)
    ctx = SimpleNamespace(
        pkg=SimpleNamespace(topology={"flow": {"audio": {"stages": [
            _stage(length_output=1), {"component": "lm", "execution": "autoregressive"}]}}},
            defaults={"temperature": 0.0, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_tokens": 1}),
        variable_resolver=SimpleNamespace(resolved=resolved, get=resolved.get, resolve_all=lambda: resolved),
        executors={"perception": object(), "lm": SimpleNamespace(_weights={}, _dag=None)},
        modules={"tokenizer": runner(eos_token_id=0)}, persistent_mode=True, primary_device="cpu", plan=None,
        _audio_windows=[f"w{i}" for i in range(windows)] if windows > 1 else None)
    for n in names:
        monkeypatch.setattr(front, n, lambda *a: None)

    class Vectors(np.ndarray):
        def to(self, dtype):
            heard.append(np.asarray(self))
            return self

    def execute(comp, phase, _):
        runs.append(resolved.get("input_features"))
        n = len(runs)
        out = np.full((1, 6, 2), n, np.float32)
        resolved["perception.output_0"] = wrap(out) if branch == "pytorch" else out.view(Vectors)
        resolved["perception.output_1"] = wrap(np.array([n + 1]))

    engine = cls(ctx, execute, None, lambda n: None, lambda n: None)
    engine._get_component_output = lambda c: resolved.get(f"{c}.output_0")
    if branch == "triton":
        engine._compute_dtype = lambda: "float32"
        engine._get_embed_weight = lambda c: SimpleNamespace(stream_logits=None)
        monkeypatch.setattr(flow, "nbxtensor", SimpleNamespace(
            cat=lambda parts, dim: np.concatenate(parts, axis=dim).view(Vectors)))
        with pytest.raises(Heard):
            engine.execute()
    else:
        engine.execute()
    want = np.concatenate([np.full((1, k + 1, 2), k, np.float32) for k in range(1, windows + 1)], axis=1)
    assert np.array_equal(unwrap(heard[0]), want)
    assert runs == ([f"w{i}" for i in range(windows)] if windows > 1 else [None])


# ---- the length the encoder is told -----------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["pytorch", "triton"])
@pytest.mark.parametrize("masks", [True, False])
def test_the_encoder_is_told_the_frames_its_creator_counts(branch, masks, tmp_path, monkeypatch):
    """NeMo 2.5's front end masks its last frame: it is in the features, zero, and not in the length."""
    import json
    from tests.unit.audio.test_the_nemo_mel_reads_its_creator_facts import _V250
    (tmp_path / "modules" / "processor").mkdir(parents=True)
    (tmp_path / "modules" / "processor" / "preprocessor_config.json").write_text(
        json.dumps({**_V250, "mask_last_frame": masks}), encoding="utf-8")
    rate = _V250["sample_rate"]
    wav = str(tmp_path / "a.wav")
    with wave.open(wav, "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate)
        f.writeframes((np.random.RandomState(0).randn(rate) * 3000).astype(np.int16).tobytes())
    resolved = {"global.audio_path": wav}
    ctx = SimpleNamespace(pkg=SimpleNamespace(topology={"flow": {"type": "audio_llm"}}, cache_path=tmp_path, defaults={}),
                          variable_resolver=SimpleNamespace(resolved=resolved), executors={}, primary_device="cpu", nbx_path_str=str(tmp_path),
                          compute_dtype=lambda *a: None)
    stages = [_stage(length_output=1)]
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.audio_utils as front
        monkeypatch.setattr(front, "get_compute_dtype", lambda c: torch.float32)
        monkeypatch.setattr(front, "get_component_input_shape", lambda c, comp: None)
        front.preprocess_audio_input(ctx, {}, stages)
    else:
        import neurobrix.triton.audio_frontend as front
        monkeypatch.setattr(front, "get_component_input_shape", lambda c, comp: None)
        monkeypatch.setattr(front, "Tensor", SimpleNamespace(from_numpy=lambda a: a))
        monkeypatch.setattr(front, "_nbx_device", SimpleNamespace(select=lambda d: None))
        front.preprocess_audio_input_np(ctx, {}, stages)
    hop = round(_V250["window_stride"] * rate)
    feats, told = resolved["global.input_features"], int(np.asarray(resolved["global.audio_signal_length"])[0])
    assert feats.shape[2] == rate // hop + 1
    assert told == rate // hop + (0 if masks else 1)
    assert all(int(np.asarray(resolved[k])[0]) == told for k in ("audio_signal_length", "global.length", "length"))


def test_no_flow_computes_the_audio_length_itself():
    assert "subsampling_factor" not in inspect.getsource(RNNTSteps)
