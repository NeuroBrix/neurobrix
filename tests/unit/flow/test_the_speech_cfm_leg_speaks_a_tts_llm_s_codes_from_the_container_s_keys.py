"""The speech CFM leg's token2wav section speaks from the keys the container carries, on both branches, and the
speech-token TTS flow hands its speech LM's codes to it.

A speech-token TTS container whose S3 generator is the token2wav layout (flow_encoder, flow_decoder and vocoder
components named in `topology.flow.speech`, the reference voice as speaker constants) carries what the solver needs
as data: the step count `vocoder.n_timesteps`, the time schedule `vocoder.t_scheduler`, whether the encoder's
look-ahead frames are kept `vocoder.finalize`, and an encoder that takes the reference mel `prompt_feat` and returns
the CFM condition `conds` itself. The fixtures below are the keys, names and shapes of the rebuilt container
(manifest family tts, flow type tts_llm, 2026-12-15): the same leg serves it and the MiniCPM-o layout (an encoder
of two inputs and two outputs, no schedule or finalize key), the latter exactly as before.

Before, the TTS flow ran one monolithic vocoder stage fed with the `gen.*` tensors of its default conditioning, the
leg hard-wired the cosine grid, built the condition on the host and ignored `--steps`.
"""
from __future__ import annotations

import math
import types
from pathlib import Path

import numpy as np
import pytest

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
# the MiniCPM-o token2wav block's keys (no schedule, no finalize)
MINICPMO_VOCODER = {"flow_input_size": 512, "mel_bins": 80, "spk_embed_dim": 192, "flow_vocab_size": 6561,
                    "inference_cfg_rate": 0.7, "n_timesteps": 10, "pre_lookahead_len": 3, "token_frame_rate": 25,
                    "up_rate": 2, "sample_rate": 24000}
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


def _engine(tmp_path, sp, to_np, from_np, enc_inputs=ENCODER_INPUTS, enc_outputs=3, resolved=None):
    """A flow handler whose three speech components are numpy fakes recording what they receive."""
    _write_constants(tmp_path)
    comps = sp["components"]
    calls = {"enc": [], "dec": [], "voc": []}
    res = dict(resolved or {})
    executors = {comps["flow_encoder"]: types.SimpleNamespace(_dag=_dag(enc_inputs, 6561)),
                 comps["flow_decoder"]: types.SimpleNamespace(_dag=_dag(["x", "mask", "mu", "t", "spks", "cond"])),
                 comps["vocoder"]: types.SimpleNamespace(_dag=_dag(["speech_feat"]))}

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
            outs = [got["mu"] * 0.5 + got["cond"] * 0.01]
        else:
            calls["voc"].append(got)
            outs = [got["speech_feat"].reshape(1, -1)]
        for i, o in enumerate(outs):
            res[f"{comp}.output_{i}"] = from_np(o)

    engine = types.SimpleNamespace(
        ctx=types.SimpleNamespace(pkg=types.SimpleNamespace(topology={"flow": {"speech": sp}}, defaults={},
                                                            cache_path=str(tmp_path)),
                                  variable_resolver=types.SimpleNamespace(resolved=res), executors=executors),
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
    assert cfm_time_grid(MINICPMO_VOCODER, 4) == _cosine(4)          # a block that names none: the cosine grid
    with pytest.raises(RuntimeError, match="t_scheduler 'linear'"):
        cfm_time_grid({**CONTAINER_SPEECH["vocoder"], "t_scheduler": "linear"}, 4)


def test_finalize_keeps_the_look_ahead_frames_and_false_cuts_them():
    from neurobrix.core.flow.speech_cfm import encoder_trim
    assert encoder_trim(CONTAINER_SPEECH["vocoder"]) == 0
    assert encoder_trim(MINICPMO_VOCODER) == 0
    assert encoder_trim({**CONTAINER_SPEECH["vocoder"], "finalize": False}) == 6
    with pytest.raises(RuntimeError, match="pre_lookahead_len"):
        encoder_trim({"finalize": False, "up_rate": 2})


def test_the_speech_codes_are_cut_at_the_encoder_s_token_table():
    from neurobrix.core.flow.speech_cfm import speech_codes
    ctx = types.SimpleNamespace(pkg=types.SimpleNamespace(topology={"flow": {"speech": _speech()}}),
                                executors={"s3gen_flow_encoder": types.SimpleNamespace(_dag=_dag(ENCODER_INPUTS, 6561))})
    assert speech_codes([6561, 5, 6560, 6562, 7], {}, ctx, "token_embed") == [5, 6560, 7]
    assert speech_codes([6561, 5, 9], {"vocoder_vocab_size": 9}, ctx, "token_embed") == [5]
    ctx.executors = {"s3gen_flow_encoder": types.SimpleNamespace(_dag=_dag(ENCODER_INPUTS))}
    with pytest.raises(RuntimeError, match="vocoder_vocab_size"):
        speech_codes([5], {}, ctx, "token_embed")


def test_the_seed_is_the_request_s_then_the_container_s_and_none_is_refused():
    from neurobrix.core.flow.speech_cfm import leg_seed
    assert leg_seed({"global.seed": 0}, {"seed": 9}) == 0
    assert leg_seed({}, {"seed": 9}) == 9
    with pytest.raises(RuntimeError, match="generation.seed"):
        leg_seed({}, {})


# ── the token2wav section, both branches ────────────────────────────────────────────────────────────────────────

class _T:   # the slice of nbxtensor.Tensor the Triton leg touches, over numpy
    def __init__(self, a):
        self.data = np.asarray(a)

    shape = property(lambda self: tuple(self.data.shape))
    dtype = property(lambda self: self.data.dtype)

    def to(self, *_a, **_k):
        return self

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
            lambda a: torch.from_numpy(np.ascontiguousarray(a)),
            lambda leg, codes: leg.token2wav(codes, SEED, "cpu", torch.float32, [1, 2]))


def _triton_leg(monkeypatch):
    import nbxtensor
    import neurobrix.triton.flow.speech_cfm as leg_mod
    monkeypatch.setattr(leg_mod, "Tensor", _T)
    monkeypatch.setattr(leg_mod, "needs_move", lambda t, d: False)
    monkeypatch.setattr(nbxtensor, "cat", lambda ts, dim=0: _T(np.concatenate([t.data for t in ts], axis=dim)))
    monkeypatch.setattr(nbxtensor, "zeros", lambda shape, dtype=None, device=None: _T(np.zeros(shape, np.float32)))
    return (leg_mod.SpeechCFMLeg, lambda t: t.data, _T,
            lambda leg, codes: leg.token2wav(codes, SEED, 0, "float32", [1, 2]))


BRANCHES = pytest.mark.parametrize("branch", [_torch_leg, _triton_leg], ids=["pytorch", "triton"])


def _speak(branch, monkeypatch, tmp_path, sp, **kw):
    leg_cls, to_np, from_np, call = branch(monkeypatch)
    engine, calls = _engine(tmp_path, sp, to_np, from_np, **kw)
    call(leg_cls(engine), list(CODES))
    return engine.ctx.variable_resolver.resolved, calls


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
    sp = _speech(vocoder=MINICPMO_VOCODER,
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


# ── the speech-token TTS flow, both branches ────────────────────────────────────────────────────────────────────

def _tts_ctx(tmp_path, resolved, speech=True):
    flow = {"type": "tts_llm", "stages": [{"component": "ve", "execution": "forward", "role": "speaker_embedding"},
                                          {"component": "t3_cfg", "execution": "autoregressive",
                                           "role": "speech_lm"}]}
    if speech:
        flow["speech"] = _speech()
    return types.SimpleNamespace(
        pkg=types.SimpleNamespace(topology={"flow": flow}, defaults={"eos_token_id": 6562, "bos_token_id": 6561},
                                  cache_path=str(tmp_path)),
        variable_resolver=types.SimpleNamespace(resolved=dict(resolved)), persistent_mode=True,
        primary_device="cuda:0",
        executors={"s3gen_flow_encoder": types.SimpleNamespace(_dag=_dag(ENCODER_INPUTS, 6561))})


def _tts_flow(which):
    """(flow class, its branch's leg module, a call of its speak step) of the PyTorch (0) or Triton (1) branch."""
    if which == 0:
        torch = pytest.importorskip("torch")
        import neurobrix.pytorch.core.flow.speech_cfm as p_leg
        import neurobrix.pytorch.core.flow.tts_llm as p_tts
        return p_tts.TTSLLMEngine, p_leg, lambda f, g, t: f._speak(g, t, "cpu", torch.float32)
    import neurobrix.triton.flow.speech_cfm as t_leg
    import neurobrix.triton.flow.tts_llm as t_tts
    return t_tts.TritonTTSLLMEngine, t_leg, lambda f, g, t: f._speak(g, t, 4)


@pytest.mark.parametrize("which", [0, 1], ids=["pytorch", "triton"])
def test_the_tts_flow_hands_its_filtered_codes_to_the_leg_s_token2wav(which, tmp_path, monkeypatch):
    cls, leg_mod, speak = _tts_flow(which)
    heard = []

    class _Leg:
        def __init__(self, engine):
            self.engine = engine

        def token2wav(self, codes, seed, device, dtype, span_ids):
            heard.append((codes, seed, span_ids))

    monkeypatch.setattr(leg_mod, "SpeechCFMLeg", _Leg)
    flow = object.__new__(cls)
    flow.ctx = _tts_ctx(tmp_path, {"global.seed": 3})
    if which == 1:
        flow._compute_dtype = lambda: "float32"
    speak(flow, [5, 6561, 6, 6562], [255, 9, 0])
    assert heard == [([5, 6], 3, [255, 9, 0])]
    assert flow.ctx.variable_resolver.resolved["global.generated_token_ids"] == [5, 6]


@pytest.mark.parametrize("which", [0, 1], ids=["pytorch", "triton"])
def test_a_tts_flow_with_no_speech_leg_is_refused_by_name(which, tmp_path):
    cls, _leg_mod, speak = _tts_flow(which)
    flow = object.__new__(cls)
    flow.ctx = _tts_ctx(tmp_path, {"global.seed": 3}, speech=False)
    if which == 1:
        flow._compute_dtype = lambda: "float32"
    with pytest.raises(RuntimeError, match="topology.flow.speech and this build carries none"):
        speak(flow, [5], [255, 0])


@pytest.mark.parametrize("rel", ["pytorch/core/flow/tts_llm.py", "triton/flow/tts_llm.py"])
def test_neither_tts_flow_reads_the_generator_group_of_the_default_conditioning(rel):
    source = (SRC / rel).read_text(encoding="utf-8")
    assert "gen." not in source and "ref_dict" not in source


def test_the_tts_family_lists_the_steps_flag():
    import yaml
    cfg = yaml.safe_load((SRC / "config" / "families" / "tts.yml").read_text(encoding="utf-8"))
    assert "--steps" in [o.get("flag") for o in cfg["inputs"]["optional"]]
