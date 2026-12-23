"""CPU oracle proofs executing the ACTUAL creator code (openai/whisper@86098128 and NVIDIA/NeMo@7192a2c94 2.2.0)
side-by-side against our engine code (QA requirement 1: never copied logic, real imported creator code).

Runs on CPU (`CUDA_VISIBLE_DEVICES=""`), zero GPU, zero model weights loaded.
Skips cleanly if the external creator checkouts are absent on a bare CI host."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

WHISPER_REF = Path("/mnt/ai_datasets/tmp/ref_3840/whisper")
NEMO_REF = Path("/mnt/ai_datasets/tmp/ref_3840/NeMo")

from neurobrix.core.flow import transducer as T
from neurobrix.core.module.audio import stt_formats as F
from neurobrix.core.module.audio import stt_longform as L
from neurobrix.core.module.audio import stt_timing as TM


@pytest.mark.skipif(not WHISPER_REF.is_dir(), reason="openai/whisper@86098128 checkout not present")
def test_oracle_whisper_timing_median_filter_dtw_and_punctuations():
    import torch
    if str(WHISPER_REF) not in sys.path:
        sys.path.insert(0, str(WHISPER_REF))
    from whisper import timing as wt

    rng = np.random.default_rng(42)
    # 1. median_filter exact match against whisper.timing.median_filter
    for width in (3, 7):
        x = rng.standard_normal((6, 12, 40)).astype(np.float32)
        ref = wt.median_filter(torch.from_numpy(x), width).numpy()
        ours = TM.median_filter(x, width)
        np.testing.assert_allclose(ours, ref, atol=1e-6)

    # 2. dtw exact match against whisper.timing.dtw
    cost = rng.standard_normal((15, 35)).astype(np.float32)
    ref_ti, ref_tj = wt.dtw(torch.from_numpy(cost))
    our_ti, our_tj = TM.dtw(cost)
    np.testing.assert_array_equal(our_ti, ref_ti)
    np.testing.assert_array_equal(our_tj, ref_tj)

    # 3. merge_punctuations exact match against whisper.timing.merge_punctuations
    prep = "\"'“¿([{-"
    app = "\"'.。,，!！?？:：”)]}、"
    raw_words = [
        (" (", [1], 0.0, 0.1, 0.9),
        ("hello", [2], 0.1, 0.4, 0.95),
        (",", [3], 0.4, 0.45, 0.8),
        (" world", [4], 0.5, 0.9, 0.92),
        ("!", [5], 0.9, 1.0, 0.88),
        (")", [6], 1.0, 1.05, 0.85),
    ]
    ref_align = [wt.WordTiming(*w) for w in raw_words]
    our_align = [TM.WordTiming(*w) for w in raw_words]
    wt.merge_punctuations(ref_align, prep, app)
    TM.merge_punctuations(our_align, prep, app)
    assert [(w.word, w.tokens, w.start, w.end) for w in our_align] == [
        (w.word, w.tokens, w.start, w.end) for w in ref_align
    ]


@pytest.mark.skipif(not WHISPER_REF.is_dir(), reason="openai/whisper@86098128 checkout not present")
def test_oracle_whisper_ranker_and_beam_search_decoder():
    import torch
    if str(WHISPER_REF) not in sys.path:
        sys.path.insert(0, str(WHISPER_REF))
    from whisper.decoding import BeamSearchDecoder, Inference, MaximumLikelihoodRanker

    # 1. MaximumLikelihoodRanker exact match across length_penalty values
    seqs = [[10, 11, 50], [10, 11, 12, 13, 50], [10, 50]]
    lps = [-2.1, -3.4, -1.2]
    for lp in (None, 0.0, 0.5, 1.0):
        ref_ranker = MaximumLikelihoodRanker(lp)
        ref_idx = ref_ranker.rank([[torch.tensor(s) for s in seqs]], [lps])[0]
        our_idx = L.rank_candidates(seqs, lps, lp)
        assert our_idx == ref_idx

    # 2. BeamSearchDecoder exact step-by-step match on deterministic logits
    eot = 50
    vocab = 60
    beam_size = 3
    rng = np.random.default_rng(123)
    # Table of logits keyed by sequence length and last token
    logit_table = rng.standard_normal((10, vocab, vocab)).astype(np.float32) * 2.0

    class DummyInference(Inference):
        def rearrange_kv_cache(self, source_indices):
            pass

    ref_dec = BeamSearchDecoder(beam_size=beam_size, eot=eot, inference=DummyInference(), patience=1.0)
    prompt = [51, 52, 53]
    tokens_t = torch.tensor([prompt] * beam_size, dtype=torch.long)
    sum_lp_t = torch.zeros(beam_size, dtype=torch.float32)
    for step in range(6):
        logits_t = torch.stack([
            torch.from_numpy(logit_table[step, int(tokens_t[b, -1])]) for b in range(beam_size)
        ])
        tokens_t, completed = ref_dec.update(tokens_t, logits_t, sum_lp_t)
        if completed:
            break
    ref_seqs_t, ref_lps = ref_dec.finalize(tokens_t.unsqueeze(0), sum_lp_t.unsqueeze(0))
    ref_winner = MaximumLikelihoodRanker(None).rank(ref_seqs_t, ref_lps)[0]
    ref_best = [int(x) for x in ref_seqs_t[0][ref_winner].tolist()[len(prompt):] if int(x) != eot]

    # Run our _decode_beam with the exact same logits and no logit filters interfering
    class FakeDec:
        def begin(self, n_beams=1):
            pass
        def logits(self, ids, at, beam=0):
            step_i = len(ids) - len(prompt)
            r = logit_table[step_i, ids[-1]]
            return np.stack([r for _ in at])
        def rearrange_kv_cache(self, source_indices):
            pass

    # Disable timestamp/suppress masking by placing timestamps/suppress above vocab range
    rules = L.Rules(
        start=tuple(prompt), languages=None, eos=eot, no_timestamps=999,
        suppress=np.array([], dtype=np.int64), begin_suppress=np.array([], dtype=np.int64),
        max_initial_timestamp=50, max_tokens=6, positions=448, temperatures=(0.0,),
        repetition_penalty=1.0, compression_ratio_threshold=2.4, logprob_threshold=-1.0,
        no_speech_threshold=0.6, no_speech=57, keeps_text=True, previous=56,
        previous_max=223, previous_max_temperature=0.5, beam_size=beam_size, patience=1.0,
    )
    orig_apply = L.apply_logit_rules
    try:
        L.apply_logit_rules = lambda row, sampled, r: row
        att = L._decode_beam(FakeDec(), rules, list(prompt), len(prompt), beam_size, 1.0, SimpleNamespace(decode=lambda ids, **kw: " ".join(map(str, ids))))
    finally:
        L.apply_logit_rules = orig_apply
    assert att.tokens == ref_best


@pytest.mark.skipif(not WHISPER_REF.is_dir(), reason="openai/whisper@86098128 checkout not present")
def test_oracle_whisper_output_formatters_exact_match():
    if str(WHISPER_REF) not in sys.path:
        sys.path.insert(0, str(WHISPER_REF))
    from whisper import utils as wu

    sample = {
        "text": "Hello world. Second line!",
        "language": "en",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.234, "text": " Hello world."},
            {"id": 1, "start": 2.5, "end": 65.789, "text": " Second line!"},
        ],
    }
    for secs in (0.0, 1.234, 65.789, 3661.5):
        assert F.format_timestamp(secs, always_include_hours=False, decimal_marker=".") == wu.format_timestamp(secs, False, ".")
        assert F.format_timestamp(secs, always_include_hours=True, decimal_marker=",") == wu.format_timestamp(secs, True, ",")

    for ref_cls, our_fn in (
        (wu.WriteTXT, F.format_txt),
        (wu.WriteVTT, F.format_vtt),
        (wu.WriteSRT, F.format_srt),
        (wu.WriteTSV, F.format_tsv),
    ):
        buf = io.StringIO()
        ref_cls(".").write_result(sample, file=buf)
        assert our_fn(sample) == buf.getvalue()


@pytest.mark.skipif(not NEMO_REF.is_dir(), reason="NVIDIA/NeMo@7192a2c94 checkout not present")
def test_oracle_nemo_220_tdt_timestamps_and_beam_maes():
    import torch
    try:
        if str(NEMO_REF) not in sys.path:
            sys.path.insert(0, str(NEMO_REF))
        from nemo.collections.asr.parts.submodules.rnnt_decoding import AbstractRNNTDecoding
        from nemo.collections.asr.parts.submodules.tdt_beam_decoding import BeamTDTInfer
        from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
    except ImportError:
        pytest.skip("NeMo runtime dependencies not installed in this venv (run with vendor_canary_ref venv)")

    # 1. Timestamps: _compute_offsets_tdt + _refine_timestamps_tdt + _get_word_offsets_subwords_sentencepiece + _get_segment_offsets
    vocab = {0: "\u2581hello", 1: "world", 2: ".", 3: "\u2581good", 4: "\u2581day", 5: "!"}
    ids_to_tokens = lambda ids: [vocab[i] for i in ids]
    ids_to_str = lambda ids: "".join(vocab[i] for i in ids).replace("\u2581", " ").strip()
    tokens = [0, 1, 2, 3, 4, 5]
    starts = [0, 2, 5, 15, 18, 22]
    durs = [2, 2, 1, 2, 3, 1]

    hyp = Hypothesis(score=0.0, y_sequence=tokens, text=[tokens], timestamp=starts, token_duration=durs)
    ref_enc = AbstractRNNTDecoding._compute_offsets_tdt(hyp)
    ref_char = [{"char": [ids_to_str([e["char"][0]]), -1], "start_offset": e["start_offset"], "end_offset": e["end_offset"]} for e in ref_enc]
    ref_enc, _ = AbstractRNNTDecoding._refine_timestamps_tdt(ref_enc, ref_char, {".", "!"})
    ref_words = AbstractRNNTDecoding._get_word_offsets_subwords_sentencepiece(ref_enc, hyp, ids_to_tokens, ids_to_str)
    ref_segs = AbstractRNNTDecoding._get_segment_offsets(ref_words, [".", "?", "!"], {".", "!"}, None)

    our_enc = TM.tdt_token_offsets(tokens, starts, durs)
    our_char = [{"char": [ids_to_str([e["char"][0]]), -1], "start_offset": e["start_offset"], "end_offset": e["end_offset"]} for e in our_enc]
    our_enc, _ = TM.refine_timestamps_tdt(our_enc, our_char, {".", "!"})
    our_words = TM.word_offsets_subwords(our_enc, ids_to_tokens, ids_to_str)
    our_segs = TM.segment_offsets_from_words(our_words, (".", "?", "!"), {".", "!"}, None)

    assert our_enc == ref_enc
    assert our_words == ref_words
    assert our_segs == ref_segs

    # 2. BeamTDTInfer (default beam + MAES) exact match on synthetic encoder/decoder/joint
    rng = np.random.default_rng(7)
    blank = 5
    durations = [0, 1, 2]
    n_frames = 6
    dim = 4
    enc_np = rng.standard_normal((1, dim, n_frames)).astype(np.float32)
    W_enc = rng.standard_normal((dim, blank + 1 + len(durations))).astype(np.float32)
    W_dec = rng.standard_normal((dim, blank + 1 + len(durations))).astype(np.float32)
    E_tok = rng.standard_normal((blank + 1, dim)).astype(np.float32)

    class FakeNeMoDecoder:
        blank_idx = blank
        vocab_size = blank + 1
        def initialize_state(self, x):
            return torch.zeros(1, 1, dim)
        def batch_select_state(self, states, idx):
            return states[:, idx:idx + 1, :]
        def score_hypothesis(self, hyp, cache):
            key = tuple(hyp.y_sequence)
            if key in cache:
                return cache[key][0], cache[key][1], None
            tok = hyp.y_sequence[-1]
            out = torch.from_numpy(E_tok[tok]).view(1, 1, dim)
            st = out.clone()
            cache[key] = (out, st)
            return out, st, None
        def batch_score_hypothesis(self, hyps, cache):
            outs, states = [], []
            for h in hyps:
                o, s, _ = self.score_hypothesis(h, cache)
                outs.append(o.squeeze(0))
                states.append(s)
            return outs, states

    class FakeNeMoJoint:
        def joint(self, f, g):
            if g.ndim == 2:
                g = g.unsqueeze(0)
            ff = f.expand(g.shape[0], -1, -1)
            out = torch.matmul(ff, torch.from_numpy(W_enc)) + torch.matmul(g, torch.from_numpy(W_dec))
            return out.unsqueeze(2)  # [B, 1, 1, V+D]

    def our_step(tok, state):
        return E_tok[tok].copy(), tok

    def our_scores(frame, dec_out):
        return enc_np[0, :, frame] @ W_enc + dec_out @ W_dec

    search = T.Search(blank=blank, durations=tuple(durations), most=5)

    for strategy, ref_stype in (("beam", "default"), ("maes", "maes")):
        ref_infer = BeamTDTInfer(
            FakeNeMoDecoder(), FakeNeMoJoint(), durations=durations, beam_size=3,
            search_type=ref_stype, score_norm=True, maes_num_steps=2,
            maes_prefix_alpha=1, maes_expansion_gamma=2.3, maes_expansion_beta=2,
        )
        ref_hyps = ref_infer.search_algorithm(
            torch.from_numpy(enc_np).transpose(1, 2), torch.tensor(n_frames)
        )
        ref_best = [int(t) for t in ref_hyps[0].y_sequence[1:]]
        cfg = T.BeamConfig(strategy=strategy, beam_size=3, score_norm=True,
                           maes_num_steps=2, maes_prefix_alpha=1,
                           maes_expansion_gamma=2.3, maes_expansion_beta=2)
        if strategy == "beam":
            our_best, _, _ = T.beam_search_tdt(n_frames, search, -1, our_step, our_scores, cfg)
        else:
            our_best, _, _ = T.maes_search_tdt(n_frames, search, -1, our_step, our_scores, cfg)
        assert our_best == ref_best, f"{strategy}: ours={our_best} != ref={ref_best}"
