"""Talker c0 codec_suppress_range contract and masking across both engine branches.

Verifies `topology.json :: flow.speech.codec_suppress_range` ([start, end) minus
codec_eos_token_id) as declared in CONTRAT_CONFIGS_CONTENEUR.md (Amendment 14):
  - strict contract validation at entry (ContractRefusal naming codec_suppress_range),
  - effective suppression of [start, end) \\ {codec_eos} on talker c0 draws under both
    stochastic (temperature, top_k, top_p, repetition_penalty with suppressed ids in
    seen_codes) and greedy (temperature == 0.0) sampling,
  - exact exemption of codec_eos_token_id inside [start, end),
  - zero suppression on MTP residual predictor draws (c_pred),
  - bit-identical frames between PyTorch and Triton branches under the same seed,
  - empty range [k, k] accepted,
  - out-of-vocab range refused without silent truncation,
  - NaN / +inf logits refused by SeededDrawStream.draw even on suppressed indices.
"""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow.placed_prompt import PlacedPrompt
from neurobrix.core.flow.speech import codec_suppressed_ids, suppress_codec_logits
from tests.unit.decoder_facts import TABLE, decoding
from tests.unit.flow._component_dtypes import SIDES, Side

F32 = np.float32
WIDTH = 4
VOCAB_TALKER = 12
VOCAB_PRED = 12
SUPPRESS_START, SUPPRESS_END = 8, 12
CODEC_EOS = 9
IM_START, SYSTEM, USER, ASSISTANT = 1, 2, 3, 4

SLOTS = {
    "backbone": "talker",
    "codec_head": "codec_head",
    "predictor": "predictor",
    "codec_embedding": "codec_embed",
    "predictor_embedding": "predictor_embed",
    "text_projection": "text_proj",
    "hidden_projection": "hidden_proj",
    "vocoder": "vocoder",
}
LEG = [*SLOTS.values(), "lm"]


def _speech_cfg(
    *,
    suppress_range=(SUPPRESS_START, SUPPRESS_END),
    codec_eos=CODEC_EOS,
    max_new_tokens=3,
    temperature=0.8,
    top_k=4,
    top_p=0.9,
    repetition_penalty=1.15,
):
    cfg = {
        "components": dict(SLOTS),
        "num_code_groups": 3,
        "codec_eos_token_id": codec_eos,
        "speakers": {"a": 10},  # 10 is inside [8, 12) so seen_codes starts with a suppressed id
        "default_speaker": "a",
        "talker_sampling": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "repetition_penalty": repetition_penalty,
        },
        "predictor": {"temperature": 0.0, "top_k": 1, "top_p": 1.0},
        "vocoder": {
            "chunk_size": 2,
            "left_context_size": 1,
            "upsample_rates": [1],
            "upsampling_ratios": [1],
            "sample_rate": 24000,
        },
        "im_start_token_id": IM_START,
        "system_token_id": SYSTEM,
        "user_token_id": USER,
        "assistant_token_id": ASSISTANT,
        "tts_bos_token_id": 5,
        "tts_eos_token_id": 6,
        "tts_pad_token_id": 7,
        "codec_a": 8,   # inside [8, 12) -> appears in initial seen_codes
        "codec_b": 11,  # inside [8, 12) -> appears in initial seen_codes
        "assistant_layout": {
            "keep_prefix": 1,
            "pad_count": 1,
            "first_text_index": 2,
            "trailing_from": 3,
            "codec_zeros_prefix": 1,
            "codec_specials_order": ["codec_a", "SPEAKER", "codec_b"],
        },
    }
    if suppress_range is not None:
        cfg["codec_suppress_range"] = list(suppress_range) if isinstance(suppress_range, tuple) else suppress_range
    return cfg


def _patch_triton_host_ops(monkeypatch):
    import nbxtensor
    from nbxtensor import Tensor

    def _sum(t, dim=None, keepdim=False):
        arr = np.asarray(t.numpy()).sum(axis=dim, keepdims=keepdim)
        return Tensor.from_numpy(np.ascontiguousarray(arr), device="cpu")

    monkeypatch.setattr(nbxtensor, "sum", _sum)
    monkeypatch.setattr(Tensor, "contiguous", lambda self: self, raising=False)


def _run_speech_leg(side_name, tmp_path, monkeypatch, speech_cfg, head_logits_fn, pred_logits_fn=None, seed=42):
    side = Side(side_name, monkeypatch)
    if side.name == "pytorch":
        from neurobrix.pytorch.core.flow.speech import SpeechLeg
    else:
        import neurobrix.triton.flow.speech as triton_speech
        from neurobrix.triton.flow.speech import SpeechLeg

        _patch_triton_host_ops(monkeypatch)
        monkeypatch.setattr(triton_speech, "needs_move", lambda tensor, device: False)

    plan = {c: "float32" for c in LEG}
    topology = decoding("vlm", "lm", components=("vision",), speech=speech_cfg)
    weights = {"lm": {TABLE: side.tensor(np.full((16, WIDTH), 0.25, F32))}}
    ctx = side.context(tmp_path, plan, topology, {}, {"global.seed": seed}, {}, weights)
    resolved = ctx.variable_resolver.resolved
    engine = SimpleNamespace(ctx=ctx)
    engine._ensure_weights_loaded = lambda component: None
    engine._unload_component_weights = lambda component: None

    counters = {"head": 0, "pred": 0}
    recorded_frames = []
    last_out = {}

    def execute(comp, *_args):
        if comp == "text_proj":
            n = int(resolved["text_proj.hidden_state"].shape[1])
            last_out[comp] = side.tensor(np.full((1, n, WIDTH), 0.5, F32))
        elif comp == "hidden_proj":
            n = int(resolved["hidden_proj.hidden_state"].shape[1])
            last_out[comp] = side.tensor(np.full((1, n, WIDTH), 0.25, F32))
        elif comp == "codec_embed":
            ids = resolved["codec_embed.input"].numpy()
            val = (ids.astype(F32) + 1.0)[..., None] * np.ones((1, 1, WIDTH), F32)
            last_out[comp] = side.tensor(val)
        elif comp == "talker":
            n = int(resolved["talker.inputs_embeds"].shape[1])
            last_out[comp] = side.tensor(np.full((1, n, WIDTH), 0.1, F32))
        elif comp == "codec_head":
            step = counters["head"]
            counters["head"] += 1
            logits = np.asarray(head_logits_fn(step), dtype=F32).reshape(1, 1, -1)
            last_out[comp] = side.tensor(logits)
        elif comp == "predictor":
            step = counters["pred"]
            counters["pred"] += 1
            g = int(resolved["predictor.head_index"].numpy().reshape(-1)[0])
            n = int(resolved["predictor.inputs_embeds"].shape[1])
            if pred_logits_fn is None:
                vec = np.zeros(VOCAB_PRED, dtype=F32)
                vec[(g + 2) % VOCAB_PRED] = 10.0
            else:
                vec = np.asarray(pred_logits_fn(step, g), dtype=F32)
            logits = np.broadcast_to(vec.reshape(1, 1, -1), (1, n, vec.size)).copy()
            last_out[comp] = side.tensor(logits)
        elif comp == "predictor_embed":
            ids = resolved["predictor_embed.input"].numpy()
            val = (ids.astype(F32) + 0.5)[..., None] * np.ones((1, 1, WIDTH), F32)
            last_out[comp] = side.tensor(val)
        elif comp == "vocoder":
            codes = resolved["vocoder.codes"].numpy()  # [1, G, T]
            recorded_frames.append(codes.copy())
            t = codes.shape[-1]
            last_out[comp] = side.tensor(np.zeros((1, 1, t), F32))
        else:
            raise AssertionError(f"Unexpected component: {comp}")

    engine._execute_component = execute
    engine._get_component_output = last_out.get

    leg = SpeechLeg(engine)
    ids = [IM_START, ASSISTANT, 11, 12, 13]
    rows = side.tensor(np.zeros((1, len(ids), WIDTH), F32))
    state = {
        "prompt": PlacedPrompt(ids, ()),
        "generated_ids": [14],
        "context_embeds": rows,
        "hidden_tap": rows,
    }
    leg.run(state)
    # Reconstruct full [T, G] frames from the vocoder calls (or last chunk when chunk_size >= T).
    # For clean inspection, collect frames via vocoder inputs when chunk_size >= max_new_tokens.
    return recorded_frames, resolved["global.output_audio"]


def _dominant_suppressed_logits(step: int) -> np.ndarray:
    """High logits (+50) on every suppressed id [8, 12) \\ {9}, low varied logits on [0, 8), -10 on eos (9)."""
    z = np.array([1.0 + 0.1 * ((i + step) % 8) for i in range(VOCAB_TALKER)], dtype=F32)
    z[SUPPRESS_START:SUPPRESS_END] = 50.0
    z[CODEC_EOS] = -10.0
    return z


@SIDES
@pytest.mark.parametrize(
    "sampling",
    [
        {"temperature": 0.9, "top_k": 4, "top_p": 0.9, "repetition_penalty": 1.2},
        {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0},
    ],
    ids=["stochastic_with_penalties", "greedy"],
)
def test_talker_c0_suppresses_range_and_leaves_predictor_unmasked(side, sampling, tmp_path, monkeypatch):
    """(a) c0 never draws in [start, end) \\ {codec_eos}; c_pred draws freely even inside [start, end)."""
    cfg = _speech_cfg(max_new_tokens=4, **sampling)
    cfg["vocoder"]["chunk_size"] = 8  # single chunk so recorded_frames[0] holds all frames

    def pred_logits(_step, g):
        # Peak inside [8, 12) (indices 10 and 11) to prove c_pred is NOT suppressed.
        v = np.zeros(VOCAB_PRED, dtype=F32)
        v[10 + (g % 2)] = 25.0
        return v

    chunks, _wav = _run_speech_leg(side, tmp_path, monkeypatch, cfg, _dominant_suppressed_logits, pred_logits, seed=123)
    codes = chunks[0][0]  # [G, T]
    c0_seq = codes[0].tolist()
    c1_seq = codes[1].tolist()
    c2_seq = codes[2].tolist()

    forbidden = set(range(SUPPRESS_START, SUPPRESS_END)) - {CODEC_EOS}
    assert len(c0_seq) == 4
    assert all(c not in forbidden for c in c0_seq), f"Suppressed code drawn: {c0_seq}"
    assert all(0 <= c < SUPPRESS_START for c in c0_seq)
    # Predictor residual groups freely drew 10 and 11 (inside [8, 12)).
    assert c1_seq == [10, 10, 10, 10]
    assert c2_seq == [11, 11, 11, 11]


def test_talker_c0_suppressed_frames_are_bit_identical_between_pytorch_and_triton(tmp_path, monkeypatch):
    """(a) Bit-for-bit parity of generated [c0, c1, c2] frames between PyTorch and Triton under the same seed."""
    pytest.importorskip("torch")
    cfg = _speech_cfg(max_new_tokens=5, temperature=0.85, top_k=5, top_p=0.92, repetition_penalty=1.15)
    cfg["vocoder"]["chunk_size"] = 8

    pt_chunks, _ = _run_speech_leg("pytorch", tmp_path / "pt", monkeypatch, deepcopy(cfg), _dominant_suppressed_logits, seed=777)
    tr_chunks, _ = _run_speech_leg("triton", tmp_path / "tr", monkeypatch, deepcopy(cfg), _dominant_suppressed_logits, seed=777)

    assert np.array_equal(pt_chunks[0], tr_chunks[0])
    c0_seq = pt_chunks[0][0, 0].tolist()
    assert len(c0_seq) == 5
    assert all(0 <= c < SUPPRESS_START for c in c0_seq)


@SIDES
def test_codec_eos_inside_suppress_range_is_exempt_and_stops_loop(side, tmp_path, monkeypatch):
    """(b) codec_eos_token_id inside [start, end) is NOT suppressed and stops generation on step 1."""
    cfg = _speech_cfg(max_new_tokens=5, temperature=0.0, top_k=1, top_p=1.0, repetition_penalty=1.0)
    cfg["vocoder"]["chunk_size"] = 8

    def head_logits(step):
        z = np.zeros(VOCAB_TALKER, dtype=F32)
        z[SUPPRESS_START:SUPPRESS_END] = 50.0  # all suppressed except CODEC_EOS (9)
        if step == 0:
            z[3] = 5.0
            z[CODEC_EOS] = -20.0
        else:
            z[3] = 5.0
            z[CODEC_EOS] = 40.0  # dominant among unsuppressed (other [8, 12) are masked to -inf)
        return z

    chunks, _ = _run_speech_leg(side, tmp_path, monkeypatch, cfg, head_logits, seed=7)
    codes = chunks[0][0]  # [G, T]
    assert codes.shape[1] == 1, f"Expected stop after 1 frame via codec_eos={CODEC_EOS}, got {codes.shape[1]}"
    assert int(codes[0, 0]) == 3


@SIDES
def test_empty_suppress_range_is_accepted_and_masks_nothing(side, tmp_path, monkeypatch):
    """(c) Empty range [k, k] is valid and suppresses zero codes."""
    cfg = _speech_cfg(suppress_range=[8, 8], max_new_tokens=2, temperature=0.0, top_k=1, top_p=1.0, repetition_penalty=1.0)
    cfg["vocoder"]["chunk_size"] = 8

    def head_logits(_step):
        z = np.zeros(VOCAB_TALKER, dtype=F32)
        z[8] = 30.0  # would be suppressed under [8, 12), must survive under [8, 8]
        return z

    chunks, _ = _run_speech_leg(side, tmp_path, monkeypatch, cfg, head_logits, seed=11)
    assert chunks[0][0, 0].tolist() == [8, 8]


@pytest.mark.parametrize(
    "bad_sp",
    [
        {},  # missing key
        {"codec_suppress_range": None},
        {"codec_suppress_range": []},
        {"codec_suppress_range": [8]},
        {"codec_suppress_range": [8, 10, 12]},
        {"codec_suppress_range": [True, 10]},
        {"codec_suppress_range": [0, False]},
        {"codec_suppress_range": [1.0, 10]},
        {"codec_suppress_range": ["8", 12]},
        {"codec_suppress_range": "8..12"},
        {"codec_suppress_range": [-1, 10]},
        {"codec_suppress_range": [12, 8]},
    ],
    ids=[
        "missing",
        "none",
        "len0",
        "len1",
        "len3",
        "bool_start",
        "bool_end",
        "float_start",
        "str_start",
        "not_list",
        "negative_start",
        "start_gt_end",
    ],
)
def test_codec_suppressed_ids_refuses_missing_or_malformed_range(bad_sp):
    """(d) ContractRefusal naming codec_suppress_range on any missing or malformed declaration."""
    with pytest.raises(ContractRefusal, match="codec_suppress_range"):
        codec_suppressed_ids(bad_sp, CODEC_EOS)


@SIDES
def test_speech_leg_refuses_missing_suppress_range_at_entry(side, tmp_path, monkeypatch):
    """(d) Both SpeechLeg branches refuse missing codec_suppress_range before running components."""
    cfg = _speech_cfg(suppress_range=None)
    with pytest.raises(ContractRefusal, match="codec_suppress_range"):
        _run_speech_leg(side, tmp_path, monkeypatch, cfg, _dominant_suppressed_logits, seed=1)


@SIDES
def test_speech_leg_refuses_suppress_range_exceeding_codec_head_vocab(side, tmp_path, monkeypatch):
    """(d) Out-of-bounds codec_suppress_range raises ContractRefusal naming codec_suppress_range and vocab size."""
    cfg = _speech_cfg(suppress_range=[8, VOCAB_TALKER + 2])  # reaches index 13 >= 12
    with pytest.raises(ContractRefusal, match=r"codec_suppress_range.*12|12.*codec_suppress_range"):
        _run_speech_leg(side, tmp_path, monkeypatch, cfg, _dominant_suppressed_logits, seed=1)


@SIDES
@pytest.mark.parametrize("bad_val", [np.nan, np.inf], ids=["nan", "posinf"])
def test_nan_or_posinf_on_suppressed_index_is_not_masked_and_still_refused(side, bad_val, tmp_path, monkeypatch):
    """(d) NaN / +inf on a suppressed index must NOT be overwritten by -inf; SeededDrawStream.draw must refuse."""
    cfg = _speech_cfg(max_new_tokens=2, temperature=0.8, top_k=4, top_p=0.9, repetition_penalty=1.0)

    def corrupted_logits(_step):
        z = np.ones(VOCAB_TALKER, dtype=F32)
        z[10] = bad_val  # index 10 is inside [8, 12) \ {9}
        return z

    with pytest.raises(ValueError, match="not finite"):
        _run_speech_leg(side, tmp_path, monkeypatch, cfg, corrupted_logits, seed=3)


def test_suppress_codec_logits_pure_helper_contracts():
    """Direct unit checks on suppress_codec_logits: copy semantics, empty range, OOB, NaN/+inf preservation."""
    sup = codec_suppressed_ids({"codec_suppress_range": [8, 12]}, CODEC_EOS)
    assert sup.dtype == np.int64
    assert sup.tolist() == [8, 10, 11]

    raw = np.arange(12, dtype=np.float64)
    masked = suppress_codec_logits(raw, sup)
    assert raw[8] == 8.0  # input not mutated
    assert np.isneginf(masked[[8, 10, 11]]).all()
    assert masked[CODEC_EOS] == float(CODEC_EOS)

    # Empty range returns input unchanged.
    empty = codec_suppressed_ids({"codec_suppress_range": [5, 5]}, CODEC_EOS)
    assert empty.size == 0 and empty.dtype == np.int64
    assert suppress_codec_logits(raw, empty) is raw

    # OOB raises ContractRefusal without silent truncation.
    with pytest.raises(ContractRefusal, match="codec_suppress_range"):
        suppress_codec_logits(np.zeros(10, dtype=np.float64), sup)

    # NaN / +inf on a suppressed index is preserved for SeededDrawStream._refuse_unusable.
    for bad in (np.nan, np.inf):
        z = np.zeros(12, dtype=np.float64)
        z[10] = bad
        out = suppress_codec_logits(z, sup)
        assert np.isnan(out[10]) if np.isnan(bad) else np.isposinf(out[10])
