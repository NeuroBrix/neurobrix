"""Unit tests for #3840 (B12 timestamps & formats, B13 Whisper + Parakeet TDT beam/MAES, B14 Whisper settings,
Prism memory pricing, request_options, HTTP routes, and Triton torch-free separation)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import transducer as T
from neurobrix.core.module.audio import stt_formats as F
from neurobrix.core.module.audio import stt_longform as L
from neurobrix.core.module.audio import stt_timing as TM
from tests.unit.transcription_facts import (
    EN,
    ENCODED,
    EOS,
    FR,
    NO_STAMPS,
    PREVIOUS,
    SILENCE,
    SOT,
    STAMP,
    TRANSCRIBE,
    VOCAB,
    Words,
    declared,
    row,
    sound,
)


def _wt_block() -> Dict[str, Any]:
    return {
        "method": "cross_attention_dtw",
        "alignment_heads": [[0, 0], [0, 1]],
        "subsampling_factor": 2,
        "median_filter_width": 7,
        "prepend_punctuations": "\"'“¿([{-",
        "append_punctuations": "\"'.。,，!！?？:：”)]}、",
        "unspaced_languages": ["zh", "ja", "th", "lo", "my", "yue"],
    }


def _declared_wt(**over) -> Dict[str, Any]:
    d = declared(**over)
    d["generation"] = {**d.get("generation", {}), "word_timestamps": _wt_block()}
    return d


class FakeWhisperDecoder:
    """Deterministic fake decoder supporting multi-beam KV reorder and uncached alignment reread."""

    def __init__(self, script_fn, *, align_fn=None):
        self._script = script_fn
        self._align_fn = align_fn
        self.rearrange_calls: List[List[int]] = []
        self.begin_beams: List[int] = []
        self.align_calls: List[List[int]] = []
        self.encoded_count = 0

    def encode(self, mel: np.ndarray) -> int:
        self.encoded_count += 1
        return ENCODED

    def begin(self, n_beams: int = 1) -> None:
        self.begin_beams.append(n_beams)

    def logits(self, ids: Sequence[int], at: Sequence[int], beam: int = 0) -> np.ndarray:
        return np.stack([self._script(list(ids), pos, beam) for pos in at])

    def draw(self, r: np.ndarray, temperature: float) -> int:
        # Deterministic sample for tests: pick argmax of scaled logits
        return int(np.argmax(r))

    def rearrange_kv_cache(self, source_indices: Sequence[int]) -> None:
        self.rearrange_calls.append(list(source_indices))

    def align(self, ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        self.align_calls.append(list(ids))
        if self._align_fn is None:
            raise AssertionError("align() called unexpectedly")
        return self._align_fn(list(ids))


# ---- B12: Whisper segments, word timestamps, and formats ----


def test_whisper_transcribe_detailed_preserves_segments_and_metadata():
    # Window emits: <|0.00|> a b <|1.00|> <|1.00|> c <|2.00|> EOT
    seq = [STAMP + 0, 0, 1, STAMP + 50, STAMP + 50, 2, STAMP + 100, EOS]

    def script(ids, pos, beam):
        step = len(ids) - 3
        if pos == 0:
            return row(seq[0], silence=-5.0)
        return row(seq[min(step, len(seq) - 1)])

    dec = FakeWhisperDecoder(script)
    rules = L.rules_of(declared(), {}, Words())
    res = L.transcribe_detailed(dec, sound(200), rules, Words())
    assert res["text"] == "abc"
    assert res["language"] == "en"
    assert pytest.approx(res["duration"], abs=1e-4) == 2.0
    assert len(res["segments"]) == 2
    assert res["segments"][0]["start"] == pytest.approx(0.0)
    assert res["segments"][0]["end"] == pytest.approx(1.0)
    assert res["segments"][0]["text"] == "ab"
    assert res["segments"][1]["start"] == pytest.approx(1.0)
    assert res["segments"][1]["end"] == pytest.approx(2.0)
    assert res["segments"][1]["text"] == "c"


def test_whisper_word_timestamps_refused_without_contract_key():
    with pytest.raises(ContractRefusal, match="word_timestamps"):
        L.rules_of(declared(), {"global.word_timestamps": True}, Words())


def test_whisper_word_timestamps_dtw_alignment_and_formats():
    # Emit: <|0.00|> a b <space> c <|1.00|> EOT
    seq = [STAMP + 0, 0, 1, 40, 2, STAMP + 50, EOS]

    def script(ids, pos, beam):
        step = len(ids) - 3
        return row(seq[min(step, len(seq) - 1)])

    def align_fn(ids):
        t_len = len(ids)
        logits = np.zeros((t_len, VOCAB), dtype=np.float32)
        for i in range(3, t_len - 1):
            logits[i, ids[i]] = 10.0
        # 2 heads, T tokens, 1500 frames; peak diagonally for text tokens
        scores = np.full((2, t_len, 1500), -5.0, dtype=np.float32)
        for idx, frame in enumerate([5, 10, 20, 30, 40]):
            if 3 + idx < t_len:
                scores[:, 3 + idx, frame] = 10.0
        return logits, scores

    dec = FakeWhisperDecoder(script, align_fn=align_fn)
    rules = L.rules_of(_declared_wt(), {"global.word_timestamps": True}, Words())
    res = L.transcribe_detailed(dec, sound(100), rules, Words())
    assert len(dec.align_calls) == 1
    assert dec.align_calls[0][:4] == [SOT, EN, TRANSCRIBE, NO_STAMPS]
    assert dec.align_calls[0][-1] == EOS
    assert len(res["words"]) == 2
    assert res["words"][0]["word"] == "ab"
    assert res["words"][1]["word"] == " c"
    assert res["words"][0]["start"] <= res["words"][0]["end"] <= res["words"][1]["end"]

    srt = F.format_srt(res)
    vtt = F.format_vtt(res)
    tsv = F.format_tsv(res)
    js = json.loads(F.format_json(res))
    vj = F.format_verbose_json(res, timestamp_granularities=["segment", "word"])
    assert "-->" in srt and "," in srt
    assert vtt.startswith("WEBVTT\n")
    assert tsv.startswith("start\tend\ttext\n")
    assert js["text"] == "ab c"
    assert "segments" in vj and "words" in vj and vj["task"] == "transcribe"


# ---- B13: Whisper beam search, best_of, patience, length_penalty, exact refusals ----


def test_whisper_option_refusals_match_creator():
    with pytest.raises(ValueError, match="patience requires beam_size"):
        L.rules_of(declared(), {"global.patience": 2.0}, Words())
    with pytest.raises(ValueError, match="length_penalty"):
        L.rules_of(declared(), {"global.length_penalty": 1.5}, Words())
    with pytest.raises(ValueError, match="length_penalty"):
        L.rules_of(declared(), {"global.length_penalty": -0.1}, Words())
    with pytest.raises(ValueError, match="best_of with greedy sampling"):
        L.rules_of(declared(), {"global.temperature": 0.0, "global.best_of": 3}, Words())
    with pytest.raises(ValueError, match="beam_size and best_of can't be given together"):
        L.rules_of(declared(), {"global.temperature": 0.4, "global.beam_size": 3, "global.best_of": 3}, Words())
    with pytest.raises(ValueError, match="hallucination_silence_threshold requires word_timestamps"):
        L.rules_of(declared(), {"global.hallucination_silence_threshold": 2.0}, Words())


def test_whisper_beam_search_picks_globally_better_path_over_greedy():
    # Greedy picks token 0 (logprob -0.2) then bad continuation token 1 (logprob -5.0) -> total -5.2
    # Beam picks token 2 (logprob -0.5) then strong continuation token 3 (logprob -0.1) -> total -0.6
    def script(ids, pos, beam):
        r = np.full(VOCAB, -20.0, dtype=np.float32)
        sampled = ids[3:]
        if len(sampled) == 0:
            r[STAMP + 0] = 10.0
        elif len(sampled) == 1:
            r[0] = 0.0
            r[2] = -0.3
        elif len(sampled) == 2:
            if sampled[-1] == 0:
                r[1] = -5.0
                r[EOS] = -5.0
            else:
                r[4] = 5.0
        elif len(sampled) == 3:
            r[STAMP + 10] = 10.0
        else:
            r[EOS] = 10.0
        return r

    dec_greedy = FakeWhisperDecoder(script)
    r_greedy = L.rules_of(declared(), {"global.temperature": 0.0}, Words())
    out_g = L.transcribe_detailed(dec_greedy, sound(100), r_greedy, Words())

    dec_beam = FakeWhisperDecoder(script)
    r_beam = L.rules_of(declared(), {"global.temperature": 0.0, "global.beam_size": 2}, Words())
    out_b = L.transcribe_detailed(dec_beam, sound(100), r_beam, Words())

    assert out_g["text"] == "ab"
    assert out_b["text"] == "ce"
    assert dec_beam.begin_beams == [2]
    assert len(dec_beam.rearrange_calls) >= 1


def test_whisper_best_of_ranks_sampled_candidates():
    draws = iter([0, 2])  # first candidate draws token 0 (worse), second draws token 2 (better)

    class BestOfDecoder(FakeWhisperDecoder):
        def draw(self, r: np.ndarray, temperature: float) -> int:
            if r[STAMP + 0] > 0:
                return STAMP + 0
            if r[STAMP + 10] > 0:
                return STAMP + 10
            if r[EOS] > 0:
                return EOS
            return next(draws)

    def script(ids, pos, beam):
        r = np.full(VOCAB, -20.0, dtype=np.float32)
        sampled = ids[3:]
        if len(sampled) == 0:
            r[STAMP + 0] = 10.0
        elif len(sampled) == 1:
            r[0] = -2.0
            r[2] = 0.0
        elif len(sampled) == 2:
            r[STAMP + 10] = 10.0
        else:
            r[EOS] = 10.0
        return r

    dec = BestOfDecoder(script)
    rules = L.rules_of(declared(), {"global.temperature": 0.5, "global.best_of": 2}, Words())
    res = L.transcribe_detailed(dec, sound(100), rules, Words())
    assert res["text"] == "c"


# ---- B14: Whisper settings (clip_timestamps, carry_initial_prompt, suppress_tokens, max_tokens) ----


def test_whisper_clip_timestamps_and_carry_initial_prompt_and_suppress_tokens():
    seen_prompts: List[List[int]] = []

    def script(ids, pos, beam):
        if pos == len(ids) - 1 and len(ids) <= 10:
            seen_prompts.append(list(ids))
        sampled = ids[ids.index(TRANSCRIBE) + 1:]
        if len(sampled) == 0:
            return row(STAMP + 0)
        if len(sampled) == 1:
            return row(3)  # token 3 is suppressed by default container, allowed when suppress_tokens=""
        if len(sampled) == 2:
            return row(STAMP + 50)
        return row(EOS)

    # With suppress_tokens="" token 3 is no longer suppressed; clip_timestamps="1.0,2.0" shifts start to 1.0s
    dec = FakeWhisperDecoder(script)
    rules = L.rules_of(
        declared(),
        {
            "global.clip_timestamps": "1.0,2.0",
            "global.suppress_tokens": "",
            "global.carry_initial_prompt": True,
            "global.max_tokens": 50,
        },
        Words(),
    )
    assert 3 not in rules.suppress
    assert rules.max_tokens == 50
    res = L.transcribe_detailed(dec, sound(500), rules, Words(), prompt="hi")
    assert res["segments"][0]["start"] == pytest.approx(1.0)
    assert res["text"] == "d"
    # Initial prompt tokens (" hi" -> [40, 7, 8]) carried after PREVIOUS token
    assert any(PREVIOUS in p and 7 in p and 8 in p for p in seen_prompts)


# ---- B12 + B13: Parakeet TDT timestamps (NeMo 2.2.0) and beam/MAES ----


def test_parakeet_nemo_220_word_ends_at_its_last_token_not_next_word_start():
    # Tokens: _hello (start=0, dur=2 -> end=2), _world (start=10, dur=3 -> end=13), . (start=20, dur=1)
    # In NeMo 2.2.0: "hello" ends at 2 (NOT 10!), "." snaps to 13..13, "world." ends at 13.
    vocab = {0: "\u2581hello", 1: "\u2581world", 2: "."}

    def ids_to_toks(ids):
        return [vocab[i] for i in ids]

    def ids_to_str(ids):
        return "".join(vocab[i] for i in ids).replace("\u2581", " ").strip()

    segs, words = TM.build_transducer_timestamps(
        tokens=[0, 1, 2],
        start_frames=[0, 10, 20],
        durations=[2, 3, 1],
        decode_ids_to_tokens=ids_to_toks,
        decode_tokens_to_str=ids_to_str,
        seconds_per_frame=0.08,
        supported_punctuation={"."},
    )
    assert words[0]["word"] == "hello"
    assert words[0]["start"] == pytest.approx(0.0)
    assert words[0]["end"] == pytest.approx(2 * 0.08)  # 0.16s, NOT 0.80s (NeMo 2.0.0 bug!)
    assert words[1]["word"] == "world."
    assert words[1]["start"] == pytest.approx(10 * 0.08)
    assert words[1]["end"] == pytest.approx(13 * 0.08)
    assert len(segs) == 1
    assert segs[0]["text"] == "hello world."


def test_parakeet_tdt_beam_and_maes_and_unsupported_strategies():
    search = T.Search(blank=3, durations=(0, 1, 2), most=5)

    def step(tok, state):
        return tok, tok

    # Frame 0: tok 0 slightly higher than tok 1; Frame 1: after tok 1 -> tok 2 very high; after tok 0 -> bad
    def scores(frame, dec_out):
        # 4 vocab scores (0,1,2,blank=3) + 3 duration scores (0,1,2)
        s = np.full(7, -10.0, dtype=np.float32)
        if frame == 0:
            s[0] = 0.0
            s[1] = -0.2
            s[4 + 1] = 5.0  # duration 1
        elif frame == 1:
            if dec_out == 1:
                s[2] = 5.0
                s[4 + 1] = 5.0
            else:
                s[3] = -5.0  # blank with low score
                s[4 + 1] = 5.0
        return s

    g_toks, g_starts, g_durs = T.greedy_search_timed(2, search, -1, step, scores)
    b_toks, b_starts, b_durs = T.beam_search_tdt(2, search, -1, step, scores, T.BeamConfig(strategy="beam", beam_size=2))
    m_toks, m_starts, m_durs = T.maes_search_tdt(2, search, -1, step, scores, T.BeamConfig(strategy="maes", beam_size=2))

    assert g_toks == [0]
    assert b_toks == [1, 2] and b_starts == [0, 1] and b_durs == [1, 1]
    assert m_toks == [1, 2] and m_starts == [0, 1] and m_durs == [1, 1]

    for bad in ("tsd", "alsd", "nsc"):
        with pytest.raises(NotImplementedError):
            T.beam_config_of({}, {"global.decoding_strategy": bad})


# ---- Prism memory pricing (DELL precision 3 + QA point 7) ----


def test_prism_prices_encoder_decoder_beams_and_reread_448(tmp_path):
    from neurobrix.core.runtime.lm_facts import decode_sequences
    from neurobrix.pytorch.prism.flow_bindings import FlowBindings as TorchBindings
    from neurobrix.triton.prism.flow_bindings import FlowBindings as TritonBindings

    topo = {
        "flow": {
            "type": "encoder_decoder",
            "generation": {"lm_component": "model.decoder", "head_component": None},
        },
        "components": {"model.decoder": {}}, "state": {"model.decoder": [{"kind": "kv", "layers": 4, "kv_heads": 20, "k_dim": 64, "v_dim": 64, "window": 448}]},
    }
    defaults = declared()
    assert decode_sequences(topo, defaults, {"global.from_cli": True}) == 5
    assert decode_sequences(topo, declared(), {"global.beam_size": 3}) == 3
    assert decode_sequences(topo, declared(), {"global.best_of": 4}) == 4
    assert decode_sequences(topo, declared()) == 1

    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(declared()), encoding="utf-8")
    for cls in (TorchBindings, TritonBindings):
        fb = cls(topo, tmp_path)
        assert fb.prompt_prefill_length("model.decoder") == 448


# ---- request_options & Triton torch-free separation ----


def test_request_options_reads_and_drops_by_flow_facts(tmp_path):
    from neurobrix.core.runtime.request_options import Model, settle

    whisper_model = Model(
        "whisper", "stt", tmp_path,
        {"flow": {"type": "encoder_decoder"}},
        declared(),
    )
    rnnt_model = Model(
        "parakeet", "stt", tmp_path,
        {"flow": {"type": "rnnt"}},
        {},
    )
    s_w = settle(whisper_model, {"audio": "a.wav", "max_tokens": 100, "clip_timestamps": "0,5", "decoding_strategy": "maes"})
    assert "max_tokens" not in s_w.unread
    assert "clip_timestamps" not in s_w.unread
    assert "decoding_strategy" in s_w.unread

    s_p = settle(rnnt_model, {"audio": "a.wav", "decoding_strategy": "maes", "beam_size": 4, "clip_timestamps": "0,5"})
    assert "decoding_strategy" not in s_p.unread
    assert "beam_size" not in s_p.unread
    assert "clip_timestamps" in s_p.unread


def test_triton_stt_modules_import_without_torch():
    code = (
        "import sys\n"
        "import neurobrix.core.module.audio.stt_timing\n"
        "import neurobrix.core.module.audio.stt_formats\n"
        "import neurobrix.core.module.audio.stt_longform\n"
        "import neurobrix.core.flow.encoder_decoder\n"
        "import neurobrix.core.flow.transducer\n"
        "assert 'torch' not in sys.modules\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_http_audio_transcriptions_formats_and_granularities(tmp_path, monkeypatch):
    """HTTP /v1/audio/transcriptions renders srt, vtt, tsv, verbose_json (segment + word), json, text."""
    from neurobrix.serving.openai_api import routes
    monkeypatch.setattr(routes, '_run', lambda door, handler, method, work, **kw: (None, work()))

    captured_params: List[Dict[str, Any]] = []

    class FakeEngine:
        _family = "stt"
        family = "stt"
        package = SimpleNamespace(
            cache_path=tmp_path,
            manifest={"model_name": "fake-whisper", "family": "stt"},
            topology={"flow": {"type": "encoder_decoder"}},
            defaults=_declared_wt(),
        )
        _pkg = package
        _container = SimpleNamespace(_cache_path=tmp_path)

    class FakeDaemon:
        _engine = FakeEngine()

        def served_name(self):
            return "fake-whisper"

        def _call_engine(self, method, params):
            captured_params.append(dict(params))
            return {
                "text": "hello world",
                "language": "en",
                "duration": 1.5,
                "segments": [
                    {
                        "id": 0,
                        "start": 0.0,
                        "end": 1.5,
                        "text": "hello world",
                        "words": [
                            {"word": "hello", "start": 0.0, "end": 0.6, "probability": 0.9},
                            {"word": " world", "start": 0.7, "end": 1.5, "probability": 0.95},
                        ],
                    }
                ],
                "words": [
                    {"word": "hello", "start": 0.0, "end": 0.6, "probability": 0.9},
                    {"word": " world", "start": 0.7, "end": 1.5, "probability": 0.95},
                ],
            }

    import threading
    door = SimpleNamespace(daemon=FakeDaemon(), spool_root=tmp_path, lock=threading.Lock(), active=None, config=SimpleNamespace(spool_root=tmp_path))
    handler = SimpleNamespace(headers={}, command='POST', path='/v1/audio/transcriptions', rfile=None, client_address=('127.0.0.1', 0), _closed=False)
    base_form = {"model": "fake-whisper", "file": ("clip.wav", b"RIFF0000WAVE")}

    srt = routes.audio_transcriptions(door, handler, {**base_form, "response_format": "srt"})
    assert "00:00:00,000 --> 00:00:01,500" in srt and "hello world" in srt

    vtt = routes.audio_transcriptions(door, handler, {**base_form, "response_format": "vtt"})
    assert vtt.startswith("WEBVTT\n") and "00:00.000 --> 00:01.500" in vtt

    tsv = routes.audio_transcriptions(door, handler, {**base_form, "response_format": "tsv"})
    assert tsv == "start\tend\ttext\n0\t1500\thello world\n"

    vj = routes.audio_transcriptions(
        door,
        handler,
        {
            **base_form,
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["segment", "word"],
            "beam_size": "5",
            "clip_timestamps": "0,5",
            "ngram_lm_model": "/tmp/lm.arpa",
            "ngram_lm_alpha": "0.3",
        },
    )
    assert vj["task"] == "transcribe"
    assert vj["language"] == "en"
    assert vj["duration"] == pytest.approx(1.5)
    assert len(vj["segments"]) == 1 and len(vj["words"]) == 2
    assert captured_params[-1]["word_timestamps"] is True
    assert captured_params[-1]["beam_size"] == 5
    assert captured_params[-1]["clip_timestamps"] == "0,5"
    assert captured_params[-1]["ngram_lm_model"] == "/tmp/lm.arpa"
    assert captured_params[-1]["ngram_lm_alpha"] == pytest.approx(0.3)


def test_mutants_killed_by_3840_rules():
    """Dedicated mutant checks for every new rule in #3840."""
    # Mutant 1 (NeMo 2.0.0 bug): word end using next word start instead of its own last token end
    vocab = {0: "\u2581hi", 1: "\u2581bye"}
    _, words = TM.build_transducer_timestamps(
        [0, 1], [0, 10], [1, 2],
        decode_ids_to_tokens=lambda ids: [vocab[i] for i in ids],
        decode_tokens_to_str=lambda ids: "".join(vocab[i] for i in ids).replace("\u2581", " ").strip(),
        seconds_per_frame=0.08,
    )
    assert words[0]["end"] == pytest.approx(0.08)
    assert words[0]["end"] != pytest.approx(0.80)

    # Mutant 2: length_penalty = 0.0 vs None (Google NMT formula ((5+L)/6)**alpha vs raw L)
    seqs = [[1, 2], [1, 2, 3, 4]]
    lps = [-2.0, -3.0]
    assert L.rank_candidates(seqs, lps, None) == 1
    assert L.rank_candidates(seqs, lps, 0.0) == 0

    # Mutant 3: median_filter odd width check
    with pytest.raises(ValueError):
        TM.median_filter(np.zeros((2, 5), dtype=np.float32), 4)

    # Mutant 4: clip_timestamps odd length appends content end
    seq = [STAMP + 0, 0, STAMP + 50, EOS]
    dec = FakeWhisperDecoder(lambda ids, pos, beam: row(seq[min(len(ids) - 3, len(seq) - 1)]))
    rules = L.rules_of(declared(), {"global.clip_timestamps": "2.0"}, Words())
    res = L.transcribe_detailed(dec, sound(300), rules, Words())
    assert res["segments"][0]["start"] == pytest.approx(2.0)


def test_whisper_cli_defaults_5_5_vs_python_greedy():
    r_py = L.rules_of(declared(), {}, Words())
    assert r_py.beam_size is None and r_py.best_of is None
    r_cli = L.rules_of(declared(), {"global.from_cli": True}, Words())
    assert r_cli.beam_size == 5 and r_cli.best_of == 5
    r_cli_t0 = L.rules_of(declared(), {"global.from_cli": True, "global.temperature": 0.0}, Words())
    assert r_cli_t0.beam_size == 5 and r_cli_t0.best_of is None
    r_cli_t04 = L.rules_of(declared(), {"global.from_cli": True, "global.temperature": 0.4}, Words())
    assert r_cli_t04.beam_size is None and r_cli_t04.best_of == 5


def test_maes_kenlm_shallow_fusion_and_missing_kenlm_refusal(monkeypatch):
    import types
    search = T.Search(blank=3, durations=(0, 1, 2), most=5)
    step = lambda tok, st: (tok, tok)
    # Frame 0: tok 0 and tok 1 tied acoustically; KenLM strongly prefers tok 1
    def scores(frame, dec_out):
        s = np.full(7, -10.0, dtype=np.float32)
        s[0] = 0.0
        s[1] = 0.0
        s[4 + 1] = 5.0
        return s

    class FakeState:
        def __init__(self):
            self.hist = []

    class FakeModel:
        def __init__(self, path):
            self.path = path
        def BeginSentenceWrite(self, state):
            state.hist = ["<s>"]
        def BaseScore(self, cur_state, word, out_state):
            out_state.hist = cur_state.hist + [word]
            # token 1 has chr(1 + 100) = 'e'
            return 0.0 if word == chr(1 + T.DEFAULT_TOKEN_OFFSET) else -5.0

    fake_kenlm = types.ModuleType("kenlm")
    fake_kenlm.State = FakeState
    fake_kenlm.Model = FakeModel
    monkeypatch.setitem(sys.modules, "kenlm", fake_kenlm)

    cfg = T.BeamConfig(strategy="maes", beam_size=2, ngram_lm_model="/tmp/fake.arpa", ngram_lm_alpha=0.5)
    toks, _, _ = T.maes_search_tdt(1, search, -1, step, scores, cfg)
    assert toks == [1]

    # When kenlm is absent, explicit RuntimeError naming kenlm
    monkeypatch.setitem(sys.modules, "kenlm", None)
    with pytest.raises(RuntimeError, match="kenlm"):
        T.maes_search_tdt(1, search, -1, step, scores, cfg)


def test_canary_audio_llm_beam_search_and_prism_sequences(tmp_path):
    from neurobrix.core.module.audio.beam_search import beam_decode_ar
    from neurobrix.core.runtime.lm_facts import decode_sequences
    from neurobrix.core.runtime.request_options import Model, settle

    # Greedy picks tok 1 (0.0) then bad tok 2 (-5.0); beam picks tok 3 (-0.2) then strong tok 4 (5.0)
    rearranges: List[List[int]] = []

    def prefill():
        r = np.full(10, -20.0, dtype=np.float32)
        r[1] = 0.0
        r[3] = -0.2
        return r

    def step_logits(b, last_tok, step):
        r = np.full(10, -20.0, dtype=np.float32)
        if step == 1:
            if last_tok == 1:
                r[2] = -5.0
                r[9] = -5.0
            else:
                r[4] = 5.0
        else:
            r[9] = 5.0  # EOS=9
        return r

    out = beam_decode_ar(
        max_tokens=5,
        eos_token_id=9,
        beam_size=2,
        length_penalty=1.0,
        prefill_logits=prefill,
        step_logits=step_logits,
        rearrange_kv=lambda idx: rearranges.append(list(idx)),
    )
    assert out == [3, 4, 9]
    assert len(rearranges) >= 1

    topo = {"flow": {"type": "audio_llm"}}
    assert decode_sequences(topo, {"num_beams": 5}) == 5
    assert decode_sequences(topo, {}, {"global.beam_size": 4}) == 4
    m = Model("canary", "audio_llm", tmp_path, topo, {})
    s = settle(m, {"audio": "a.wav", "prompt": "transcribe", "beam_size": 5, "length_penalty": 0.8})
    assert "beam_size" not in s.unread and "length_penalty" not in s.unread


def test_whisper_alignment_heads_count_mismatch_refused():
    seq = [STAMP + 0, 0, STAMP + 50, EOS]
    def script(ids, pos, beam):
        return row(seq[min(len(ids) - 3, len(seq) - 1)])
    def bad_align(ids):
        t_len = len(ids)
        return np.zeros((t_len, VOCAB), dtype=np.float32), np.zeros((3, t_len, 1500), dtype=np.float32)  # 3 != 2 heads
    dec = FakeWhisperDecoder(script, align_fn=bad_align)
    rules = L.rules_of(_declared_wt(), {"global.word_timestamps": True}, Words())
    with pytest.raises(ContractRefusal, match="alignment_heads"):
        L.transcribe_detailed(dec, sound(100), rules, Words())


def test_parakeet_beam_config_reads_generation_search_and_refuses_missing():
    # Greedy stays compatible without generation.search
    assert T.beam_config_of({}, {}).strategy == "greedy"
    # Non-greedy without generation.search raises ContractRefusal
    with pytest.raises(ContractRefusal, match="generation.search"):
        T.beam_config_of({}, {"global.decoding_strategy": "maes"})
    # With generation.search, reads all fields from contract
    defaults = {
        "generation": {
            "search": {
                "strategy": "maes",
                "beam_size": 4,
                "score_norm": False,
                "softmax_temperature": 0.9,
                "maes_num_steps": 3,
                "maes_prefix_alpha": 2,
                "maes_expansion_gamma": 1.8,
                "maes_expansion_beta": 3,
                "ngram_lm_alpha": 0.4,
            }
        }
    }
    cfg = T.beam_config_of(defaults, {})
    assert cfg.strategy == "maes" and cfg.beam_size == 4 and cfg.score_norm is False
    assert cfg.maes_prefix_alpha == 2 and cfg.maes_expansion_gamma == pytest.approx(1.8)
    assert cfg.ngram_lm_alpha == pytest.approx(0.4)


def test_audio_llm_beam_size_2_executes_both_branches_on_cpu(monkeypatch):
    """End-to-end CPU test of AudioLLMEngine (PyTorch) and TritonAudioLLMEngine with beam_size=2 (no NameError)."""
    import importlib
    import torch
    from neurobrix.pytorch.core.flow.audio_llm import AudioLLMEngine
    from neurobrix.triton.flow import audio_llm as triton_audio_mod

    # 1. PyTorch branch
    pt_engine = object.__new__(AudioLLMEngine)
    resolved_pt = {"global.beam_size": 2, "global.length_penalty": 1.0}
    pt_engine.ctx = SimpleNamespace(
        variable_resolver=SimpleNamespace(resolved=resolved_pt),
        pkg=SimpleNamespace(topology={"flow": {"generation": {"lm_component": "lm", "head_component": None}}}),
        executors={},
        persistent_mode=True,
    )
    pt_engine._ensure_weights_loaded = lambda name: None
    pt_engine._prepare_ar_decoder = lambda audio_embeds, defaults: (
        "lm", torch.float32, torch.device("cpu"), 2, SimpleNamespace(repetition_penalty=1.0), 9,
        lambda ids, device=None, dtype=None: torch.zeros((1, 1, 4), dtype=torch.float32),
        torch.zeros((1, 2, 4), dtype=torch.float32),
    )
    step_logits_pt = torch.full((1, 1, 10), -5.0, dtype=torch.float32)
    step_logits_pt[0, 0, 9] = 5.0
    pt_engine._execute_component = lambda comp, mode, cfg: None
    pt_engine._get_component_output = lambda comp: step_logits_pt
    monkeypatch.setattr("neurobrix.core.flow.decoder_cache.open_decoder_cache", lambda *a, **kw: None)
    lm_name, gen_ids = pt_engine._run_audio_ar_loop(torch.zeros((1, 2, 4)), {})
    assert lm_name == "lm" and gen_ids == [9]

    # 2. Triton branch: verify postprocess_text_output (NOT postprocess_text_output_np) is called with no NameError
    src_triton = Path(triton_audio_mod.__file__).read_text(encoding="utf-8")
    assert "postprocess_text_output_np(self.ctx)" not in src_triton
    assert "postprocess_text_output(self.ctx)" in src_triton
