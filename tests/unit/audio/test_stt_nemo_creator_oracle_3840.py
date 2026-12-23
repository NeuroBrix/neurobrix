"""NeMo 2.2.0 creator-oracle parity proof for #3840 (CPU only, synthetic TDT model, zero weights)."""
from __future__ import annotations

import dataclasses
import importlib
import logging
import os
import random
import sys
import types
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from neurobrix.core.flow import transducer as TR
from neurobrix.core.module.audio import stt_timing as TM

REF_ROOT = Path(os.environ.get("NBX_CREATOR_REF_DIR", "/mnt/ai_datasets/tmp/ref_3840"))


def _require_nemo() -> Path:
    path = REF_ROOT / "NeMo"
    if path.exists():
        return path
    if os.environ.get("NBX_REQUIRE_CREATOR_ORACLE") == "1" or Path("/mnt/ai_datasets").exists():
        pytest.fail(f"NeMo creator oracle checkout missing at {path}; set NBX_CREATOR_REF_DIR or clone creator repo.")
    pytest.skip(f"Creator checkout not present on this host ({path})")


def _load_nemo_modules(nemo_root: Path):
    saved = dict(sys.modules)
    def _mod(name: str, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        m.__path__ = []
        sys.modules[name] = m
        return m
    class _T: pass
    class _LG:
        def warning(self, *a, **k): pass
        info = warning
    class _NT:
        def __init__(self, *a, **k): pass
    @dataclasses.dataclass
    class _CC: pass
    class _St:
        def __init__(self): self.h = ""
    class _KM:
        def __init__(self, _p): pass
        def BeginSentenceWrite(self, st): st.h = "<"
        def BaseScore(self, a, w, b):
            b.h = w
            return -((ord(a.h) * 7 + ord(w) * 13) % 11) / 4.0
    logging.mode = None
    for n in "nemo nemo.core nemo.collections nemo.collections.common nemo.collections.common.tokenizers nemo.collections.asr nemo.collections.asr.parts".split():
        _mod(n)
    _mod("nemo.collections.asr.modules", rnnt_abstract=types.SimpleNamespace(AbstractRNNTDecoder=_T, AbstractRNNTJoint=_T))
    _mod("nemo.core.classes", Typing=_T, typecheck=lambda *a, **k: (lambda f: f))
    _mod("nemo.core.neural_types", AcousticEncodedRepresentation=_NT, HypothesisType=_NT, LengthsType=_NT, NeuralType=_NT)
    _mod("nemo.utils", logging=_LG(), logging_mode=types.SimpleNamespace(ONCE=1))
    _mod("nemo.collections.asr.parts.submodules").__path__ = [str(nemo_root / "nemo/collections/asr/parts/submodules")]
    _mod("nemo.collections.asr.parts.utils").__path__ = [str(nemo_root / "nemo/collections/asr/parts/utils")]
    _mod("nemo.collections.asr.parts.submodules.rnnt_beam_decoding", pack_hypotheses=lambda h: h, BeamRNNTInferConfig=_CC)
    _mod("nemo.collections.asr.parts.submodules.rnnt_greedy_decoding", GreedyBatchedRNNTInferConfig=_CC)
    _mod("nemo.collections.asr.parts.submodules.ctc_beam_decoding", DEFAULT_TOKEN_OFFSET=100)
    _mod("nemo.collections.asr.parts.utils.asr_confidence_utils", ConfidenceConfig=_CC, ConfidenceMixin=_T)
    _mod("nemo.collections.common.tokenizers.aggregate_tokenizer", AggregateTokenizer=_T)
    _mod("nemo.collections.common.tokenizers.tokenizer_spec", TokenizerSpec=_T)
    _mod("omegaconf", OmegaConf=_T)
    _mod("kenlm", State=_St, Model=_KM)
    bd = importlib.import_module("nemo.collections.asr.parts.submodules.tdt_beam_decoding")
    rd = importlib.import_module("nemo.collections.asr.parts.submodules.rnnt_decoding")
    hyp_cls = importlib.import_module("nemo.collections.asr.parts.utils.rnnt_utils").Hypothesis
    return bd, rd, hyp_cls, saved


def test_nemo_220_tdt_beam_maes_kenlm_and_timestamps_match_creator():
    torch = pytest.importorskip("torch")
    nemo_root = _require_nemo()
    BD, RD, Hypothesis, saved = _load_nemo_modules(nemo_root)
    try:
        D = 5
        for sd, st_type, lm in ((0, "default", None), (1, "maes", None), (2, "maes", "x"), (3, "default", None), (4, "maes", "x"), (5, "maes", None)):
            r = random.Random(sd)
            g = np.random.default_rng(sd)
            V, durs, nf = 6, [0, 1, 2], 5
            enc = g.normal(0, 1.5, (nf, D)).astype(np.float32)
            We = g.normal(0, 1.2, (D, V + 1 + len(durs))).astype(np.float32)
            Wd = g.normal(0, 1.0, (D, V + 1 + len(durs))).astype(np.float32)
            E = g.normal(0, 1.0, (V + 1, D)).astype(np.float32)
            We[:, V] *= 1.5
            out_fn = lambda tok, st: (E[tok] * 0.7 + st * 0.6).astype(np.float32)
            class _Dc:
                blank_idx = V
                vocab_size = V
                def initialize_state(self, _x): return torch.zeros(1, 1, D)
                def batch_select_state(self, b, _i): return b
                def score_hypothesis(self, h, cache):
                    k = tuple(h.y_sequence)
                    if k not in cache:
                        o = torch.from_numpy(out_fn(h.y_sequence[-1], h.dec_state.numpy().reshape(-1))).view(1, 1, D)
                        cache[k] = (o, o.clone())
                    return cache[k][0], cache[k][1], None
                def batch_score_hypothesis(self, hs, cache):
                    a, b = [], []
                    for h in hs:
                        o, st, _ = self.score_hypothesis(h, cache)
                        a.append(o[0]); b.append(st)
                    return a, b
            class _J:
                def joint(self, f, d):
                    if d.ndim == 2: d = d[None]
                    return (f.expand(d.shape[0], -1, -1) @ torch.from_numpy(We) + d @ torch.from_numpy(Wd)).unsqueeze(2)
            beam, temp, sn = r.choice([2, 3]), r.choice([1.0, 0.8]), r.random() < 0.5
            kw = dict(maes_num_steps=2, maes_prefix_alpha=1, maes_expansion_gamma=2.3, maes_expansion_beta=2)
            b = BD.BeamTDTInfer(_Dc(), _J(), durations=durs, beam_size=beam, search_type=st_type, score_norm=sn, softmax_temperature=temp, ngram_lm_model=lm, ngram_lm_alpha=0.3, **kw)
            b.set_decoding_type("subword")
            h = b.search_algorithm(torch.from_numpy(enc)[None], torch.tensor(nf))[0]
            ref = [int(x) for x in h.y_sequence[1:]]
            cfg = TR.BeamConfig(strategy="beam" if st_type == "default" else st_type, beam_size=beam, score_norm=sn, softmax_temperature=temp, ngram_lm_model=lm, ngram_lm_alpha=0.3, **kw)
            fn = TR.beam_search_tdt if st_type == "default" else TR.maes_search_tdt
            toks, s0, du = fn(nf, TR.Search(V, tuple(durs), 10), np.zeros(D, np.float32), lambda t, s: (out_fn(t, s), out_fn(t, s)), lambda f, o: enc[f] @ We + o @ Wd, cfg)
            assert toks == ref
            assert [a + b_ for a, b_ in zip(s0, du)] == [int(x) for x in h.timestamp[1:]]

        voc = ["▁hello", "ing", "▁world", ".", "▁next", "!", "▁cat", ","]
        spn = {ch for x in voc for ch in x if unicodedata.category(ch).startswith("P")}
        i2t = lambda ids: [voc[i] for i in ids]
        i2s = lambda ids: "".join(voc[i] for i in ids).replace("▁", " ").strip()
        toks = [0, 1, 2, 3, 4, 5, 6, 7]
        ss, ds = [0, 2, 4, 8, 12, 14, 15, 17], [2, 2, 2, 1, 2, 0, 2, 1]
        class _RDx(RD.AbstractRNNTDecoding):
            def __init__(self):
                self.blank_id, self.supported_punctuation, self.word_seperator = len(voc), spn, " "
                self.segment_seperators, self.segment_gap_threshold = [".", "?", "!"], 3
                self._compute_offsets, self._refine_timestamps = self._compute_offsets_tdt, self._refine_timestamps_tdt
            decode_tokens_to_str = lambda self, i: i2s(i)
            decode_ids_to_tokens = lambda self, i: i2t(i)
            decode_tokens_to_lang = decode_ids_to_langs = None
        hy = Hypothesis(score=0.0, y_sequence=toks, text=(list(toks), None, None), timestamp=list(ss), token_duration=list(ds))
        _RDx().compute_rnnt_timestamps(hy)
        segs, words = TM.build_transducer_timestamps(
            toks, ss, ds, decode_ids_to_tokens=i2t, decode_tokens_to_str=i2s,
            seconds_per_frame=1.0, supported_punctuation=spn, segment_delimiter_tokens=(".","?","!"), segment_gap_threshold=3,
        )
        assert [(w["word"], w["start_offset"], w["end_offset"]) for w in hy.timestamp["word"]] == [(w["word"], w["start"], w["end"]) for w in words]
        assert [(g["segment"], g["start_offset"], g["end_offset"]) for g in hy.timestamp["segment"]] == [(s["text"], s["start"], s["end"]) for s in segs]
        for s in segs:
            assert " ".join(w["word"] for w in s["words"]) == s["text"]
    finally:
        for k in list(sys.modules):
            if k not in saved:
                sys.modules.pop(k, None)
        sys.modules.update(saved)
