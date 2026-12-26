"""The speech CFM leg's token2wav section speaks from the keys the container carries, on both branches, and the
speech-token TTS flow hands its speech LM's codes to it.

A speech-token TTS container whose S3 generator is the token2wav layout (flow_encoder, flow_decoder and vocoder
components named in `topology.flow.speech`, the reference voice as speaker constants) carries what the solver needs
as data: the step count `vocoder.n_timesteps`, the time schedule `vocoder.t_scheduler`, whether the encoder's
look-ahead frames are kept `vocoder.finalize`, and an encoder that takes the reference mel `prompt_feat` and returns
the CFM condition `conds` itself. The fixtures below are the keys, names and shapes of the rebuilt container
(manifest family tts, flow type tts_llm, 2026-12-15): the same leg serves it and the omni speech layout (an encoder
of two inputs and two outputs), the latter exactly as before. Both carry the schedule and the finalize key: a block
missing either is refused by name, and so is a request with no seed in it or its container, before any decode.

Before, the TTS flow ran one monolithic vocoder stage fed with the `gen.*` tensors of its default conditioning, the
leg hard-wired the cosine grid, built the condition on the host and ignored `--steps`.
"""
from __future__ import annotations

import json
import math
import types
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.runtime.resolution.denoiser_step import timestep_in
from neurobrix.core.runtime.run_seed import run_seed
from tests.unit.decoder_facts import Executor
from tests.unit.sound_facts import SOXR

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"

MEL = 80
TP, CODES = 3, [11, 12, 13, 14]            # prompt tokens, generated speech codes
TM = 2 * (TP + len(CODES))                 # the encoder's mel extent (up_rate 2)
PROMPT_MEL = (np.arange(2 * TP * MEL, dtype=np.float32).reshape(2 * TP, MEL) / 100.0)
XVEC = np.full((1, 192), 0.25, dtype=np.float32)
PTOKS = np.array([[1, 2, 3]], dtype=np.int32)
SEED = 5

# topology.flow.speech of the rebuilt speech-token TTS container, verbatim
CONTAINER_SPEECH = {
    "components": {"flow_encoder": "s3gen_flow_encoder", "flow_decoder": "s3gen_flow_decoder",
                   "vocoder": "s3gen_vocoder"},
    "default_speaker": "default",
    "speaker_constants": "speech_speaker_dict",
    "vocoder": {"mel_bins": 80, "spk_embed_dim": 192, "inference_cfg_rate": 0.7, "n_timesteps": 10,
                "t_scheduler": "cosine", "finalize": True, "pre_lookahead_len": 3, "up_rate": 2,
                "sample_rate": 24000},
}
# the omni speech layout's token2wav block (a two-output encoder), with the schedule and finalize keys its build writes
TWO_OUTPUT_VOCODER = {"flow_input_size": 512, "mel_bins": 80, "spk_embed_dim": 192, "flow_vocab_size": 6561,
                      "inference_cfg_rate": 0.7, "n_timesteps": 10, "t_scheduler": "cosine", "finalize": True,
                      "pre_lookahead_len": 3, "token_frame_rate": 25, "up_rate": 2, "sample_rate": 24000}
ENCODER_INPUTS = ["token", "embedding", "prompt_feat"]        # the rebuilt container's s3gen_flow_encoder graph
COND_MARK = 7.0                                               # the fake graph's conds differ from a host build


def _speech(vocoder=None, components=None):
    sp = {k: (dict(v) if isinstance(v, dict) else v) for k, v in CONTAINER_SPEECH.items()}
    if vocoder is not None:
        sp["vocoder"] = vocoder
    if components is not None:
        sp["components"] = components
    return sp


def _write_constants(root: Path):
    from safetensors.numpy import save_file
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    save_file({"speech_speaker_dict.default.xvector": XVEC, "speech_speaker_dict.default.prompt_tokens": PTOKS,
               "speech_speaker_dict.default.prompt_mel": PROMPT_MEL},
              str(root / "runtime" / "speech_constants.safetensors"))


def _dag(names, embed_rows=None):
    tensors = {f"input::{n}": {"input_name": n} for n in names}
    if embed_rows is not None:
        tensors["w0"] = {"weight_name": "token_embed.weight", "shape": [embed_rows, 512]}
    return {"tensors": tensors}


def _engine(tmp_path, sp, to_np, from_np, dtype, enc_inputs=ENCODER_INPUTS, enc_outputs=3, resolved=None, decoder=None,
            mark=None, timestep_dtype="float32"):
    """A flow handler whose three speech components are numpy fakes recording what they receive (`decoder`: the
    flow decoder's output from its inputs, when given). The plan computes those three components in `dtype`, and no
    other: a dtype asked for a component the container does not name is a KeyError."""
    _write_constants(tmp_path)
    comps = sp["components"]
    if timestep_dtype:
        place = tmp_path / "components" / comps["flow_decoder"]
        place.mkdir(parents=True, exist_ok=True)
        (place / "profile.json").write_text(json.dumps({"config": {"timestep_dtype": timestep_dtype}}))
    calls = {"enc": [], "dec": [], "voc": []}
    res = dict(resolved or {})
    executors = {comps["flow_encoder"]: types.SimpleNamespace(_dag=_dag(enc_inputs, 6561)),
                 comps["flow_decoder"]: types.SimpleNamespace(_dag=_dag(["x", "mask", "mu", "t", "spks", "cond"])),
                 comps["vocoder"]: types.SimpleNamespace(_dag=_dag(["speech_feat"]))}

    if mark is not None:
        executors["mark"] = types.SimpleNamespace(
            _dag={"input_tensor_ids": ["w"], "tensors": {"w": {"input_name": "wave", "dtype": "float32"}}},
            run=lambda inputs: {"out": from_np(mark(to_np(inputs["wave"])))})

    def execute(comp, *_a):
        got = {k.split(".", 1)[1]: to_np(v) for k, v in res.items() if k.startswith(comp + ".")
               and not k.split(".", 1)[1].startswith("output_")}
        for k in [k for k in res if k.startswith(comp + ".output_")]:
            del res[k]
        if comp == comps["flow_encoder"]:
            calls["enc"].append(got)
            n = 2 * got["token"].shape[1]
            h = np.broadcast_to((np.arange(n, dtype=np.float32) / 10.0)[None, :, None], (1, n, MEL)).copy()
            outs = [h, np.full((1, MEL), 0.5, dtype=np.float32)]
            if enc_outputs == 3:
                conds = np.zeros((1, MEL, n), dtype=np.float32)
                pf = got["prompt_feat"][0]
                conds[0, :, :pf.shape[0]] = pf.T
                outs.append(conds + COND_MARK)
        elif comp == comps["flow_decoder"]:
            calls["dec"].append(got)
            outs = [decoder(got) if decoder is not None else got["mu"] * 0.5 + got["cond"] * 0.01]
        else:
            calls["voc"].append(got)
            outs = [got["speech_feat"].reshape(1, -1)]
        for i, o in enumerate(outs):
            res[f"{comp}.output_{i}"] = from_np(o)

    engine = types.SimpleNamespace(
        ctx=types.SimpleNamespace(pkg=types.SimpleNamespace(topology={"flow": {"speech": sp, "type": "tts_llm" if mark else "vlm"}}, defaults={},
                                                            cache_path=str(tmp_path)),
                                  variable_resolver=types.SimpleNamespace(resolved=res), executors=executors,
                                  compute_dtype={c: dtype for c in {**comps, "mark": "mark"}.values()}.__getitem__),
        _ensure_weights_loaded=lambda c: None, _execute_component=execute,
        _get_component_output=lambda c: res.get(f"{c}.output_0"))
    return engine, calls


def _cosine(n):
    return [1.0 - math.cos(v * 0.5 * math.pi) for v in np.linspace(0.0, 1.0, n + 1)]


def _times_are(calls, n):
    """The decoder met the n-step cosine grid, one step per call (times as the fp32 input they ride in)."""
    got = [float(d["t"][0]) for d in calls["dec"]]
    return len(got) == n and np.allclose(got, _cosine(n)[:n], rtol=0, atol=1e-6)


# ── the pure readers both branches share (core/flow/speech_cfm.py) ──────────────────────────────────────────────

def test_the_request_s_steps_come_before_the_container_s_and_none_is_refused():
    from neurobrix.core.flow.speech_cfm import cfm_steps
    voc = CONTAINER_SPEECH["vocoder"]
    assert cfm_steps({}, voc) == 10
    assert cfm_steps({"global.num_inference_steps": 4}, voc) == 4
    with pytest.raises(RuntimeError, match="n_timesteps"):
        cfm_steps({}, {k: v for k, v in voc.items() if k != "n_timesteps"})
    with pytest.raises(RuntimeError, match="at least one step"):
        cfm_steps({"global.num_inference_steps": 0}, voc)


def test_the_time_grid_is_the_named_schedule_and_an_unknown_one_is_refused():
    from neurobrix.core.flow.speech_cfm import cfm_time_grid
    assert cfm_time_grid(CONTAINER_SPEECH["vocoder"], 10) == _cosine(10)
    assert cfm_time_grid(TWO_OUTPUT_VOCODER, 4) == _cosine(4)
    with pytest.raises(RuntimeError, match="'t_scheduler' = 'linear'"):
        cfm_time_grid({**CONTAINER_SPEECH["vocoder"], "t_scheduler": "linear"}, 4)


def _without(key):
    return {k: v for k, v in CONTAINER_SPEECH["vocoder"].items() if k != key}


def test_a_vocoder_block_that_names_no_schedule_or_does_not_say_finalize_is_refused():
    from neurobrix.core.flow.speech_cfm import cfm_time_grid, encoder_trim
    with pytest.raises(ContractRefusal, match="vocoder has no 't_scheduler'"):
        cfm_time_grid(_without("t_scheduler"), 4)
    with pytest.raises(ContractRefusal, match="vocoder has no 'finalize'"):
        encoder_trim(_without("finalize"))


def test_finalize_keeps_the_look_ahead_frames_and_false_cuts_them():
    from neurobrix.core.flow.speech_cfm import encoder_trim
    assert encoder_trim(CONTAINER_SPEECH["vocoder"]) == 0
    assert encoder_trim(TWO_OUTPUT_VOCODER) == 0
    assert encoder_trim({**CONTAINER_SPEECH["vocoder"], "finalize": False}) == 6
    with pytest.raises(RuntimeError, match="pre_lookahead_len"):
        encoder_trim({"finalize": False, "up_rate": 2})


def test_the_speech_codes_are_cut_at_the_encoder_s_token_table():
    from neurobrix.core.flow.speech_cfm import speech_codes
    ctx = types.SimpleNamespace(pkg=types.SimpleNamespace(topology={"flow": {"speech": _speech()}}),
                                executors={"s3gen_flow_encoder": types.SimpleNamespace(_dag=_dag(ENCODER_INPUTS, 6561))})
    assert speech_codes([6561, 5, 6560, 6562, 7], ctx, "token_embed") == [5, 6560, 7]
    ctx.executors = {"s3gen_flow_encoder": types.SimpleNamespace(_dag=_dag(ENCODER_INPUTS))}
    with pytest.raises(RuntimeError, match="holds no token table"):
        speech_codes([5], ctx, "token_embed")


# ── the token2wav section, both branches ────────────────────────────────────────────────────────────────────────

class _T:   # the slice of nbxtensor.Tensor the Triton leg touches, over numpy
    def __init__(self, a):
        self.data = np.asarray(a)

    shape = property(lambda self: tuple(self.data.shape))
    dtype = property(lambda self: self.data.dtype)

    def to(self, dtype=None, **_k):
        import torch
        return _T(torch.from_numpy(self.data).bfloat16().float().numpy()) if str(dtype).endswith("bfloat16") else self

    def contiguous(self):
        return self

    def transpose(self, a, b):
        return _T(np.swapaxes(self.data, a, b))

    def reshape(self, shape):
        return _T(self.data.reshape(shape))

    def numpy(self):
        return self.data

    def __getitem__(self, idx):
        return _T(self.data[idx])

    def __add__(self, o):
        return _T(self.data + (o.data if isinstance(o, _T) else o))

    def __sub__(self, o):
        return _T(self.data - (o.data if isinstance(o, _T) else o))

    def __mul__(self, o):
        return _T(self.data * (o.data if isinstance(o, _T) else o))

    __rmul__ = __mul__

    @staticmethod
    def from_numpy(a, device=None):
        return _T(a)


def _torch_leg(monkeypatch):
    torch = pytest.importorskip("torch")
    import neurobrix.pytorch.core.flow.speech_cfm as leg_mod
    return (leg_mod.SpeechCFMLeg, lambda t: t.detach().float().numpy() if t.dtype.is_floating_point else t.numpy(),
            lambda a: torch.from_numpy(np.ascontiguousarray(a)), torch.float32,
            lambda leg, codes, seed=SEED, dropped=0: leg.token2wav(codes, seed, "cpu", [1, 2], dropped))


def _triton_leg(monkeypatch):
    import nbxtensor
    import neurobrix.triton.flow.speech_cfm as leg_mod
    monkeypatch.setattr(leg_mod, "Tensor", _T)
    monkeypatch.setattr(leg_mod, "needs_move", lambda t, d: False)
    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=0: _T(np.concatenate([t.data for t in ts], axis=dim)))
    monkeypatch.setattr(nbxtensor, "zeros", lambda shape, dtype=None, device=None: _T(np.zeros(shape, np.float32)))
    return (leg_mod.SpeechCFMLeg, lambda t: t.data, _T, nbxtensor.DType.float32,
            lambda leg, codes, seed=SEED, dropped=0: leg.token2wav(codes, seed, 0, [1, 2], dropped))


BRANCHES = pytest.mark.parametrize("branch", [_torch_leg, _triton_leg], ids=["pytorch", "triton"])


def _speak(branch, monkeypatch, tmp_path, sp, seed=SEED, dropped=0, **kw):
    leg_cls, to_np, from_np, dtype, call = branch(monkeypatch)
    engine, calls = _engine(tmp_path, sp, to_np, from_np, dtype, **kw)
    call(leg_cls(engine), list(CODES), seed, dropped)
    return engine.ctx.variable_resolver.resolved, calls


def _np(v):
    """A leg output (torch tensor or the Triton fake) as numpy."""
    return v.data if isinstance(v, _T) else v.detach().float().numpy()


@BRANCHES
def test_the_container_s_encoder_takes_the_reference_mel_and_its_conds_condition_the_solver(branch, monkeypatch,
                                                                                            tmp_path):
    resolved, calls = _speak(branch, monkeypatch, tmp_path, _speech())
    (enc,) = calls["enc"]
    assert enc["token"].tolist() == [[1, 2, 3] + CODES]
    assert np.array_equal(enc["prompt_feat"], PROMPT_MEL[None])
    for dec in calls["dec"]:
        assert dec["cond"].shape == (2, MEL, TM)
        assert np.allclose(dec["cond"][0, :, :2 * TP], PROMPT_MEL.T + COND_MARK)   # the graph's conds, not a host build
        assert np.array_equal(dec["cond"][1], np.zeros((MEL, TM)))
        assert np.array_equal(dec["mask"], np.ones((2, 1, TM)))
    assert _times_are(calls, 10)
    (voc,) = calls["voc"]
    assert voc["speech_feat"].shape == (1, MEL, TM - 2 * TP)
    assert resolved["global.audio_sample_rate"] == 24000
    assert np.asarray(resolved["global.output_audio"].data if hasattr(resolved["global.output_audio"], "data")
                      else resolved["global.output_audio"]).shape == (MEL * (TM - 2 * TP),)


@BRANCHES
def test_the_request_s_steps_set_the_solver_s_step_count(branch, monkeypatch, tmp_path):
    _, calls = _speak(branch, monkeypatch, tmp_path, _speech(), resolved={"global.num_inference_steps": 4})
    assert _times_are(calls, 4)


@BRANCHES
def test_a_two_output_encoder_keeps_the_host_condition_and_the_cosine_grid(branch, monkeypatch, tmp_path):
    sp = _speech(vocoder=TWO_OUTPUT_VOCODER,
                 components={"flow_encoder": "flow_encoder", "flow_decoder": "flow_dit", "vocoder": "hift"})
    resolved, calls = _speak(branch, monkeypatch, tmp_path, sp, enc_inputs=["token", "embedding"], enc_outputs=2)
    (enc,) = calls["enc"]
    assert "prompt_feat" not in enc and "global.prompt_feat" not in resolved
    host = np.zeros((MEL, TM), dtype=np.float32)
    host[:, :2 * TP] = PROMPT_MEL.T
    assert all(np.array_equal(d["cond"][0], host) for d in calls["dec"])
    assert _times_are(calls, 10)


@BRANCHES
def test_finalize_false_cuts_the_look_ahead_frames_off_the_solver(branch, monkeypatch, tmp_path):
    sp = _speech(vocoder={**CONTAINER_SPEECH["vocoder"], "finalize": False})
    _, calls = _speak(branch, monkeypatch, tmp_path, sp)
    for dec in calls["dec"]:
        assert dec["x"].shape == dec["mu"].shape == dec["cond"].shape == (2, MEL, TM - 6)
        assert dec["mask"].shape == (2, 1, TM - 6)
    assert calls["voc"][0]["speech_feat"].shape == (1, MEL, TM - 6 - 2 * TP)


@BRANCHES
def test_an_encoder_that_takes_the_reference_mel_but_returns_no_conds_is_refused(branch, monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="conds"):
        _speak(branch, monkeypatch, tmp_path, _speech(), enc_outputs=2)


@BRANCHES
@pytest.mark.parametrize("key", ["t_scheduler", "finalize"])
def test_the_leg_refuses_a_vocoder_block_without_a_solver_fact(branch, key, monkeypatch, tmp_path):
    with pytest.raises(ContractRefusal, match=f"vocoder has no '{key}'"):
        _speak(branch, monkeypatch, tmp_path, _speech(vocoder=_without(key)))


@BRANCHES
def test_the_sound_of_the_last_code_is_made_and_not_given(branch, monkeypatch, tmp_path):
    """resemble-ai/chatterbox@ab55923c mtl_tts.py:349-352: the vocoder hears every code, the sound is cut after it."""
    sp = _speech({**CONTAINER_SPEECH["vocoder"], "ref_hop_length": MEL})
    whole, _ = _speak(branch, monkeypatch, tmp_path, sp)
    cut, calls = _speak(branch, monkeypatch, tmp_path, sp, dropped=1)
    whole, cut = _np(whole["global.output_audio"]), _np(cut["global.output_audio"])
    assert len(whole) == len(CODES) * 2 * MEL and np.array_equal(cut, whole[:(len(CODES) - 1) * 2 * MEL])
    assert calls["enc"][0]["token"].tolist() == [[1, 2, 3] + CODES]


@BRANCHES
def test_a_speech_token_tts_gives_back_its_sound_with_its_creator_s_mark(branch, monkeypatch, tmp_path):
    """Brought to the mark's rate, handed to the container's own component, brought back at the length that gives; the sound
    of a flow of another kind is given as the vocoder made it."""
    pytest.importorskip("soxr")
    plain, _ = _speak(branch, monkeypatch, tmp_path, _speech())
    plain, heard = _np(plain["global.output_audio"]), []
    sp = _speech()
    sp["components"]["watermark"] = "mark"
    sp["watermark"] = {"sample_rate": 32000, "resampler": SOXR}

    def mark(wave):
        heard.append(wave)
        return wave * 0.0 + 0.25
    resolved, _ = _speak(branch, monkeypatch, tmp_path, sp, mark=mark)
    (wave,), marked = heard, _np(resolved["global.output_audio"])
    assert wave.shape == (1, math.ceil(len(plain) * 32000 / 24000)) and abs(wave.mean() - plain.mean()) < 1e-2
    twice = math.ceil(wave.shape[1] * 24000 / 32000)        # never cut back to the length it had
    assert marked.shape == (twice,) and twice == len(plain) + 1 and np.allclose(marked[100:-100], 0.25, atol=1e-3)
    for key in ("sample_rate", "resampler"):
        with pytest.raises(ContractRefusal, match=f"watermark has no '{key}'"):
            _speak(branch, monkeypatch, tmp_path, {**sp, "watermark": {k: v for k, v in sp["watermark"].items() if k != key}}, mark=mark)
    with pytest.raises(ContractRefusal, match="has no 'watermark'"):
        _speak(branch, monkeypatch, tmp_path, _speech(), mark=mark)


@pytest.mark.parametrize("own, asked, speaks", [("default", None, "default"), (None, "Default", "default"), (None, None, None)])
def test_a_model_without_a_voice_of_its_own_refuses_a_request_that_names_none(own, asked, speaks):
    from neurobrix.core.flow.speech_cfm import speaker_key
    sp = {**_speech(), "default_speaker": own}
    names = ["speech_speaker_dict.default.xvector"]
    if speaks is None:
        from neurobrix.core.runtime.request_options import MissingInput
        with pytest.raises(MissingInput, match="no voice of its own.*'default'") as refused:
            speaker_key(sp, {}, names)
        assert refused.value.flag == "--speaker", "the request's own fault, which a server answers with a 400"
    else:
        assert speaker_key(sp, {"global.speaker": asked}, names) == (f"speech_speaker_dict.{speaks}", speaks)
    del sp["default_speaker"]
    with pytest.raises(ContractRefusal, match="has no 'default_speaker'"):
        speaker_key(sp, {"global.speaker": asked}, names)


def _x0(seed):
    from nbxtensor.random import seeded_gaussian
    return seeded_gaussian(seed, (1, MEL, TM)).astype(np.float32)[0]


@BRANCHES
def test_the_solver_starts_from_the_gaussian_of_the_seed_it_is_handed(branch, monkeypatch, tmp_path):
    seen = []
    for seed in (5, 6, 5):
        _, calls = _speak(branch, monkeypatch, tmp_path, _speech(), seed=seed,
                          resolved={"global.num_inference_steps": 1})
        (dec,) = calls["dec"]
        assert np.array_equal(dec["x"][0], _x0(seed)) and np.array_equal(dec["x"][1], _x0(seed))
        seen.append(dec["x"][0])
    assert not np.array_equal(seen[0], seen[1]) and np.array_equal(seen[0], seen[2])


C_ROW, U_ROW = 0.3, -0.2      # the fake decoder's velocity on the conditional and the unconditional row


def _guided_decoder(got):
    out = np.empty_like(got["x"])
    out[0], out[1] = C_ROW, U_ROW
    return out


@BRANCHES
@pytest.mark.parametrize("rate", [0.7, 0.25])
def test_a_solver_step_moves_the_noise_by_the_cfg_combine_at_the_container_s_rate(branch, rate, monkeypatch,
                                                                                 tmp_path):
    sp = _speech(vocoder={**CONTAINER_SPEECH["vocoder"], "inference_cfg_rate": rate})
    resolved, _ = _speak(branch, monkeypatch, tmp_path, sp, resolved={"global.num_inference_steps": 1},
                         decoder=_guided_decoder)
    # one step of the cosine grid spans [0, 1]: x1 = x0 + (1 + r) * c - r * u
    want = _x0(SEED) + ((1.0 + rate) * C_ROW - rate * U_ROW)
    assert np.allclose(_np(resolved["global.output_audio"]), want[:, 2 * TP:].reshape(-1), rtol=0, atol=1e-5)


# ── the speech-token TTS flow, both branches ────────────────────────────────────────────────────────────────────

#: the sampling a T3 container declares (contract 2.7.3, min_p 2.7.3 amendment 6); the flows read it, never a literal
_SAMPLING = {"temperature": 0.8, "top_p": 0.95, "min_p": 0.05, "repetition_penalty": 1.2}


@BRANCHES
def test_the_solver_s_step_takes_the_dtype_the_container_names(branch, monkeypatch, tmp_path):
    """`config.timestep_dtype` of the flow decoder: its steps are the creator's cast of the grid."""
    _resolved, calls = _speak(branch, monkeypatch, tmp_path, _speech(), timestep_dtype="bfloat16")
    grid = [1.0 - np.cos(v * 0.5 * np.pi) for v in np.linspace(0.0, 1.0, len(calls["dec"]) + 1)][:-1]
    fed = [float(c["t"][0]) for c in calls["dec"]]
    assert fed == [timestep_in("bfloat16", t) for t in fed] and fed != [np.float32(t) for t in grid]
    np.testing.assert_allclose(fed, grid, rtol=2 ** -8)


@BRANCHES
def test_a_flow_decoder_that_names_no_step_dtype_is_refused(branch, monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="profile.json"):
        _speak(branch, monkeypatch, tmp_path, _speech(), timestep_dtype=None)


def _tts_ctx(tmp_path, resolved, speech=True, defaults=None, persistent=True):
    flow = {"type": "tts_llm", "stages": [
        {"component": "ve", "execution": "forward", "role": "speaker_embedding"},
        {"component": "t3_cfg", "execution": "autoregressive", "role": "speech_lm",
         "auxiliary_weights": {"text_emb": "te", "speech_emb": "se", "speech_head": "sh"}}]}
    if speech:
        flow["speech"] = _speech()
    res = dict(resolved)
    return types.SimpleNamespace(
        pkg=types.SimpleNamespace(topology={"flow": flow}, cache_path=str(tmp_path),
                                  defaults={"speech_stop_token_id": 6562, "speech_start_token_id": 6561,
                                            "speech_start_positions": [0, 0], **_SAMPLING, **(defaults or {})}),
        variable_resolver=types.SimpleNamespace(resolved=res, resolve_all=lambda: dict(res)),
        persistent_mode=persistent, primary_device="cuda:0", modules={"tokenizer": object()},
        executors={"s3gen_flow_encoder": types.SimpleNamespace(_dag=_dag(ENCODER_INPUTS, 6561)),
                   "t3_cfg": Executor(_weights={
                       "te": np.zeros((256, 4)), "se": np.zeros((6563, 4)), "sh": np.zeros((6563, 4))})})


def _tts_flow(which):
    """(flow class, its branch's leg module, a call of its speak step) of the PyTorch (0) or Triton (1) branch."""
    if which == 0:
        pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.speech_cfm as p_leg
        import neurobrix.pytorch.core.flow.tts_llm as p_tts
        return p_tts.TTSLLMEngine, p_leg, lambda f, g, t, seed=3: f._speak(g, t, seed, "cpu", 0)
    import neurobrix.triton.flow.speech_cfm as t_leg
    import neurobrix.triton.flow.tts_llm as t_tts
    return t_tts.TritonTTSLLMEngine, t_leg, lambda f, g, t, seed=3: f._speak(g, t, seed, 4, 0)


@pytest.mark.parametrize("which", [0, 1], ids=["pytorch", "triton"])
def test_the_tts_flow_hands_its_filtered_codes_to_the_leg_s_token2wav(which, tmp_path, monkeypatch):
    cls, leg_mod, speak = _tts_flow(which)
    heard = []

    class _Leg:
        def __init__(self, engine):
            self.engine = engine

        def token2wav(self, codes, seed, device, span_ids, dropped=0):
            heard.append((codes, seed, span_ids))

    monkeypatch.setattr(leg_mod, "SpeechCFMLeg", _Leg)
    flow = object.__new__(cls)
    flow.ctx = _tts_ctx(tmp_path, {"global.seed": 3})
    speak(flow, [5, 6561, 6, 6562], [255, 9, 0])
    assert heard == [([5, 6], 3, [255, 9, 0])]
    assert flow.ctx.variable_resolver.resolved["global.generated_token_ids"] == [5, 6]


@pytest.mark.parametrize("which", [0, 1], ids=["pytorch", "triton"])
def test_a_tts_flow_with_no_speech_leg_is_refused_by_name(which, tmp_path):
    cls, _leg_mod, speak = _tts_flow(which)
    flow = object.__new__(cls)
    flow.ctx = _tts_ctx(tmp_path, {"global.seed": 3}, speech=False)
    with pytest.raises(RuntimeError, match="topology.flow.speech and this build carries none"):
        speak(flow, [5], [255, 0])


def _leg_recorder(rec):
    class _Leg:
        def __init__(self, engine):
            self.engine = engine

        def token2wav(self, codes, seed, device, span_ids, dropped=0):
            rec["log"].append("token2wav")
            rec["leg"].append((codes, seed))
    return _Leg


def _draw(rec):
    """The seeded draw: what its generator yields next is recorded; it draws two speech codes, then the stop id."""
    def draw(_row, _temperature, top_p=None, min_p=None, seen_ids=(), repetition_penalty=None, rng=None):
        rec["draw"].append(int(rng.randint(2 ** 31)))
        return [5, 6, 6562][len(seen_ids)]
    return draw


def _record():
    return {"tok": [], "lm": [], "draw": [], "leg": [], "log": [], "unload": []}


def _pytorch_run(tmp_path, monkeypatch, resolved, defaults, speech=True, persistent=True):
    """The PyTorch speech-token TTS flow, its tokenizer, voice encoder, speech LM forward and leg faked."""
    torch = pytest.importorskip("torch")
    import neurobrix.core.flow.decoder_cache as dcache
    import neurobrix.pytorch.core.flow.speech_cfm as p_leg
    import neurobrix.pytorch.core.flow.tts_llm as p_tts
    rec = _record()
    flow = object.__new__(p_tts.TTSLLMEngine)
    flow.ctx = _tts_ctx(tmp_path, resolved, speech, defaults, persistent)
    flow.ctx.compute_dtype = {"t3_cfg": torch.float32}.__getitem__
    flow.ctx.primary_device = "cpu"
    flow._tokenize_tts_prompt = lambda *_: rec["tok"].append(1) or torch.tensor([[255, 9, 0]])
    flow._run_voice_encoder = lambda st: None
    flow._resolve_t3_sampling_and_cfg = lambda *_: (4, 0.8, 0.95, 0.05, 1.2, 6562, 6561, False, 1.0, None, None)
    flow._ensure_weights_loaded = lambda c: None
    flow._build_t3_contexts = lambda *a: (torch.zeros(1, 3, 4), None, torch.zeros(6563, 4), None,
                                          torch.zeros(6563, 4))
    flow._t3_step_logits = lambda lm, *a: rec["lm"].append(lm) or torch.zeros(1, 1, 6563)
    flow._unload_component_weights = lambda c: rec["log"].append(("unload", c))
    monkeypatch.setattr(dcache, "open_decoder_cache", lambda *a: None)
    monkeypatch.setattr(p_tts, "draw_from_masked_logits", _draw(rec))
    monkeypatch.setattr(p_tts, "release_flow_memory", lambda d: rec["log"].append("release"))
    monkeypatch.setattr(p_leg, "SpeechCFMLeg", _leg_recorder(rec))
    return flow, rec


def _triton_run(tmp_path, monkeypatch, resolved, defaults, speech=True, persistent=True):
    """The Triton speech-token TTS flow, its tokenizer, speech LM forward, host projection and leg faked."""
    import neurobrix.triton.flow.decoder_cache as tcache
    import neurobrix.triton.flow.speech_cfm as t_leg
    import neurobrix.triton.flow.tts_llm as t_tts
    rec = _record()
    # the speech LM runs unguided: its contract 2.2 config.guidance_mode is none (amendment 14)
    (tmp_path / "components" / "t3_cfg").mkdir(parents=True, exist_ok=True)
    (tmp_path / "components" / "t3_cfg" / "profile.json").write_text(
        json.dumps({"config": {"guidance_mode": "none"}}), encoding="utf-8")
    flow = object.__new__(t_tts.TritonTTSLLMEngine)
    flow.ctx = _tts_ctx(tmp_path, {"global.prompt": "hi", "global.max_tokens": 4, **resolved}, speech, defaults,
                        persistent)
    flow._ensure_weights_loaded = lambda c: None
    flow._build_conditioning_via_graph = lambda *a: np.zeros((1, 2, 4), np.float32)
    flow._execute_component = lambda c, *a: rec["lm"].append(c)
    flow._unload_component_weights = lambda c: rec["log"].append(("unload", c))
    monkeypatch.setattr(t_tts, "_nbx_device", types.SimpleNamespace(select=lambda i: None))
    monkeypatch.setattr(t_tts, "Tensor", _T)
    monkeypatch.setattr(t_tts, "tts_llm_text_ids", lambda *_: rec["tok"].append(1) or [255, 9, 0])
    monkeypatch.setattr(t_tts, "float32_host", np.asarray)
    monkeypatch.setattr(t_tts, "_get_component_output", lambda ctx, c: np.zeros((1, 1, 4)))
    monkeypatch.setattr(t_tts, "_project_speech_logits_host", lambda out, w: np.zeros((1, 1, 6563)))
    monkeypatch.setattr(tcache, "open_decoder_cache", lambda *a: None)
    monkeypatch.setattr(t_tts, "draw_from_masked_logits", _draw(rec))
    monkeypatch.setattr(t_tts, "release_flow_memory", lambda d: rec["log"].append("release"))
    monkeypatch.setattr(t_leg, "SpeechCFMLeg", _leg_recorder(rec))
    return flow, rec


RUNS = pytest.mark.parametrize("run", [_pytorch_run, _triton_run], ids=["pytorch", "triton"])


@RUNS
@pytest.mark.parametrize("asked", [{"global.seed": None}, {}], ids=["seed-none", "seed-absent"])
def test_a_request_with_no_seed_in_it_or_its_container_is_refused_before_any_decode(run, asked, tmp_path,
                                                                                    monkeypatch):
    flow, rec = run(tmp_path, monkeypatch, asked, {})
    with pytest.raises(RuntimeError, match="nor the container \\(runtime/defaults.json 'seed'\\) declares a seed"):
        flow.execute()
    assert rec["tok"] == [] and rec["lm"] == [] and rec["draw"] == [] and rec["leg"] == []


@RUNS
def test_a_tts_container_with_no_speech_block_is_refused_by_execute_before_any_decode(run, tmp_path, monkeypatch):
    flow, rec = run(tmp_path, monkeypatch, {"global.seed": 3}, {}, speech=False)
    with pytest.raises(RuntimeError, match="topology.flow.speech and this build carries none"):
        flow.execute()
    assert rec["tok"] == [] and rec["lm"] == [] and rec["draw"] == []


@RUNS
@pytest.mark.parametrize("request_seed, container_seed, seed", [(3, 9, 3), (None, 9, 9), (0, 9, 0)])
def test_the_speech_lm_and_the_leg_run_under_the_request_s_one_seed(run, request_seed, container_seed, seed, tmp_path,
                                                                   monkeypatch):
    recorded = run_seed({"global.seed": request_seed}, {"seed": container_seed})          # as the executor records it
    flow, rec = run(tmp_path, monkeypatch, {"global.seed": recorded}, {})
    flow.execute()
    rs = np.random.RandomState(seed)
    assert rec["draw"] == [int(rs.randint(2 ** 31)) for _ in range(3)]       # the speech LM's sampler
    assert rec["leg"] == [([5, 6], seed)]                                    # the leg's solver noise


@RUNS
def test_a_non_persistent_run_unloads_the_speech_components_after_the_leg(run, tmp_path, monkeypatch):
    flow, rec = run(tmp_path, monkeypatch, {"global.seed": 3}, {}, persistent=False)
    flow.execute()
    after = rec["log"][rec["log"].index("token2wav") + 1:]
    assert sorted(c for _, c in after[:-1]) == ["s3gen_flow_decoder", "s3gen_flow_encoder", "s3gen_vocoder"]
    assert after[-1] == "release"


@pytest.mark.parametrize("rel", ["pytorch/core/flow/tts_llm.py", "triton/flow/tts_llm.py"])
def test_neither_tts_flow_reads_the_generator_group_of_the_default_conditioning(rel):
    source = (SRC / rel).read_text(encoding="utf-8")
    assert "gen." not in source and "ref_dict" not in source


def test_the_tts_family_lists_the_steps_flag():
    import yaml
    cfg = yaml.safe_load((SRC / "config" / "families" / "tts.yml").read_text(encoding="utf-8"))
    assert "--steps" in [o.get("flag") for o in cfg["inputs"]["optional"]]
