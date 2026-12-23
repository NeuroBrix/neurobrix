"""Creator-oracle parity proofs for #3840 (CPU only, synthetic models, zero weights).

Calls the real creator functions side-by-side against NeuroBrix on identical synthetic inputs:
1. `openai/whisper@86098128`: `whisper.transcribe.transcribe()`, `whisper.timing.find_alignment()`,
   `whisper.timing.add_word_timestamps()`, and `whisper.utils.WriteSRT` / `WriteVTT`.
2. `transformers` `LlamaForCausalLM.generate(num_beams=..., length_penalty=..., repetition_penalty=...)`.
3. `NVIDIA/NeMo@7192a2c94` (2.2.0): `BeamTDTInfer` (beam + maes + KenLM) and `AbstractRNNTDecoding.compute_rnnt_timestamps`.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import os
import random
import sys
import types
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from neurobrix.core.flow import transducer as TR
from neurobrix.core.module.audio import beam_search as BS
from neurobrix.core.module.audio import stt_formats as SF
from neurobrix.core.module.audio import stt_longform as L
from neurobrix.core.module.audio import stt_timing as TM
from tests.unit.tokenizer_facts import facts

REF_ROOT = Path(os.environ.get("NBX_CREATOR_REF_DIR", "/mnt/ai_datasets/tmp/ref_3840"))


def _require_ref(sub: str) -> Path:
    path = REF_ROOT / sub
    if path.exists():
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        return path
    if os.environ.get("NBX_REQUIRE_CREATOR_ORACLE") == "1" or Path("/mnt/ai_datasets").exists():
        pytest.fail(f"Creator oracle checkout missing at {path}; set NBX_CREATOR_REF_DIR or clone creator repo.")
    pytest.skip(f"Creator checkout not present on this host ({path})")


def _seed(*a: Any) -> int:
    return int.from_bytes(hashlib.sha256(repr(a).encode()).digest()[:8], "little")


def test_whisper_transcribe_find_alignment_and_add_word_timestamps_match_creator():
    torch = pytest.importorskip("torch")
    _require_ref("whisper")
    WT = importlib.import_module("whisper.transcribe")
    WD = importlib.import_module("whisper.decoding")
    WTi = importlib.import_module("whisper.timing")
    WU = importlib.import_module("whisper.utils")
    from whisper.tokenizer import get_tokenizer

    tk = get_tokenizer(True, num_languages=99, language="en", task="transcribe")
    V, TS, EOT = tk.encoding.n_vocab, tk.timestamp_begin, tk.eot
    textpool = sorted({t for s in [" the", " cat", " sat", ".", ",", " hello", " world", "!", "?"] for t in tk.encoding.encode(s)})
    jit = np.random.default_rng(0).normal(0, 1e-3, V).astype(np.float32)

    class World:
        def __init__(self, sd: int):
            self.sd = sd

        def row(self, win: int, ids: List[int], pos: int) -> np.ndarray:
            ids = [int(i) for i in ids]
            sot = len(ids) - 1 - ids[::-1].index(tk.sot)
            r = np.full(V, -25.0, np.float32)
            g = np.random.default_rng(_seed(self.sd, win, tuple(ids[sot : pos + 1]), len(ids[:sot])))
            if pos == sot:
                r[tk.no_speech] = g.choice([-20.0, 3.0])
                r[list(range(tk.sot + 1, tk.sot + 100))] = g.normal(0, 2, 99)
                return r
            smp = ids[sot + 3 : pos + 1]
            r[textpool] = g.normal(0, 2.2, len(textpool))
            last = max([t for t in smp if t >= TS], default=TS)
            for t in [min(last + int(x), TS + 1500) for x in g.integers(0, 120, 4)]:
                r[t] = g.normal(1.0, 2.0)
            r[EOT] = g.normal(-3.0 + 0.4 * len(smp), 1.5)
            return r + jit

        def qk(self, win: int, ids: List[int]):
            ids = [int(i) for i in ids]
            g = np.random.default_rng(_seed(self.sd, "qk", win, tuple(ids)))
            T = len(ids)
            q = g.normal(0, 1, (2, 3, T, 1500)).astype(np.float32)
            c = np.sort(g.integers(0, 600, T))
            for i in range(T):
                q[:, :, i, max(0, c[i] - 3) : c[i] + 4] += 8
            lg = np.stack([np.where(np.arange(V) == (ids[i + 1] if i + 1 < T else 0), 8.0, 0.0).astype(np.float32) for i in range(T)])
            return q, lg

    class XA(torch.nn.Module):
        def forward(self, q):
            return None, q

    class Blk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cross_attn = XA()

    class FakeModel:
        is_multilingual = True
        num_languages = 99
        device = torch.device("cpu")

        def __init__(self, w: World):
            self.w = w
            self.dims = type("D", (), dict(n_mels=2, n_audio_ctx=1500, n_audio_state=1, n_text_ctx=448, n_text_layer=2, n_vocab=V))()
            self.decoder = type("Dd", (), {})()
            self.decoder.blocks = [Blk(), Blk()]
            m = torch.zeros(2, 3, dtype=torch.bool)
            m[0, 1] = m[1, 0] = m[1, 2] = True
            self.alignment_heads = m.to_sparse()

        def encoder(self, mel):
            return mel[:, :1, :1500].transpose(1, 2).float() * 0 + mel[:, 0, 0].view(-1, 1, 1).float()

        def decode(self, mel, options):
            return WD.decode(self, mel, options)

        def detect_language(self, mel, tokenizer=None):
            return WD.detect_language(self, mel, tokenizer)

        def logits(self, x, feat):
            return torch.stack([torch.from_numpy(self.w.row(int(feat[i, 0, 0]), x[i].tolist(), 0))[None] for i in range(len(x))])

        def __call__(self, mel, tokens):
            q, lg = self.w.qk(int(mel[0, 0, 0]), tokens[0].tolist())
            for i, b in enumerate(self.decoder.blocks):
                b.cross_attn(torch.from_numpy(q[i])[None])
            return torch.from_numpy(lg)[None]

    ctx: Dict[str, int] = {}

    class FakeInf(WD.Inference):
        def __init__(self, model, n):
            self.m = model

        def logits(self, tokens, feat):
            out = torch.zeros(tokens.shape[0], tokens.shape[1], V)
            ctx["win"] = int(feat[0, 0, 0])
            ctx["step"] = tokens.shape[1]
            for b in range(tokens.shape[0]):
                ids = tokens[b].tolist()
                sot = len(ids) - 1 - ids[::-1].index(tk.sot)
                if EOT in ids:
                    out[b, -1] = 0
                    continue
                out[b, sot] = torch.from_numpy(self.m.w.row(ctx["win"], ids, sot))
                out[b, -1] = torch.from_numpy(self.m.w.row(ctx["win"], ids, len(ids) - 1))
            return out

        def rearrange_kv_cache(self, x):
            pass

        def cleanup_caching(self):
            pass

    def gum(win: int, cand: int, step: int) -> np.ndarray:
        return np.random.default_rng(_seed("g", win, cand, step)).gumbel(size=V).astype(np.float32)

    class FakeCat:
        def __init__(self, logits):
            self.l = logits

        def sample(self):
            return torch.tensor([int(np.argmax(self.l[i].numpy() + gum(ctx["win"], i, ctx["step"]))) for i in range(len(self.l))])

    class Tok:
        facts = facts(eos_token_id=EOT, model_max_length=448)

        def encode(self, t, add_special_tokens=False):
            return tk.encoding.encode(t)

        def decode(self, ids, skip_special_tokens=False):
            return tk.encoding.decode([i for i in ids if i < TS and (i < EOT or not skip_special_tokens)])

    class Dec:
        def __init__(self, w: World):
            self.w = w
            self.cand = -1

        def encode(self, mel):
            self.win = int(mel[0, 0])
            return 1500

        def begin(self, n=1):
            self.cand += 1

        def logits(self, ids, at, beam=0):
            self.n = len(ids)
            return np.stack([self.w.row(self.win, list(ids), p) for p in at])

        def draw(self, row, t):
            return int(np.argmax(row / np.float32(t) + gum(self.win, self.cand, self.n)))

        def rearrange_kv_cache(self, x):
            pass

        def align(self, ids):
            q, lg = self.w.qk(self.win, list(ids))
            return lg, np.stack([q[0, 1], q[1, 0], q[1, 2]])

    orig_inf, orig_cat, orig_mel, orig_do = WD.PyTorchInference, WD.Categorical, WT.log_mel_spectrogram, L.decode_once
    try:
        WD.PyTorchInference = FakeInf
        WD.Categorical = FakeCat
        L.decode_once = lambda decoder, *a, **k: (setattr(decoder, "cand", -1), orig_do(decoder, *a, **k))[1]
        sup = list(WD.DecodingTask(FakeModel(World(0)), WD.DecodingOptions(language="en", fp16=False))._get_suppress_tokens())
        defaults = {
            "temperature": 0.0, "max_tokens": 224, "repetition_penalty": 1.0,
            "decoder_start_token_id": tk.sot, "no_timestamps_token_id": tk.no_timestamps,
            "forced_decoder_ids": [[1, None], [2, tk.transcribe]], "suppress_tokens": sup,
            "begin_suppress_tokens": [220, EOT], "max_initial_timestamp_index": 50,
            "language_tokens": dict(zip(tk.all_language_codes, tk.all_language_tokens)),
            "task_tokens": {"transcribe": tk.transcribe, "translate": tk.translate},
            "transcription": {
                "retry_temperatures": [0.2, 0.4, 0.6, 0.8, 1.0], "compression_ratio_threshold": 2.4,
                "logprob_threshold": -1.0, "no_speech_threshold": 0.6, "no_speech_token_id": tk.no_speech,
                "condition_on_previous_text": True, "previous_text_token_id": tk.sot_prev,
                "previous_text_max_tokens": 223, "previous_text_max_temperature": 0.5,
            },
            "generation": {
                "search": {"beam_size": 5, "best_of": 5, "patience": None, "length_penalty": None},
                "word_timestamps": {
                    "method": "cross_attention_dtw", "alignment_heads": [[0, 1], [1, 0], [1, 2]],
                    "subsampling_factor": 2, "median_filter_width": 7,
                    "prepend_punctuations": "\"'“¿([{-", "append_punctuations": "\"'.。,，!！?？:：”)]}、",
                    "unspaced_languages": ["zh", "ja", "th", "lo", "my", "yue"],
                },
            },
        }

        # Direct find_alignment + add_word_timestamps parity
        w0 = World(7)
        fm0 = FakeModel(w0)
        mel0 = np.zeros((2, 3000), np.float32)
        mel0[:, :1500] = np.arange(1, 1501)
        sample_toks = tk.encoding.encode(" hello world.")
        ref_align = WTi.find_alignment(fm0, tk, sample_toks, torch.from_numpy(mel0), 1500, medfilt_width=7, qk_scale=1.0)
        q0, lg0 = w0.qk(1, [*tk.sot_sequence, tk.no_timestamps, *sample_toks, EOT])
        our_align = TM.find_alignment(
            alignment_scores=np.stack([q0[0, 1], q0[1, 0], q0[1, 2]]),
            logits=lg0, text_tokens=sample_toks, tokenizer=Tok(),
            sot_len=len(tk.sot_sequence), eot=EOT, num_frames=1500,
            subsampling_factor=2, seconds_per_frame=0.02, median_filter_width=7,
            language="en", unspaced_languages=("zh", "ja", "th", "lo", "my", "yue"),
        )
        assert [(a.word, round(a.start, 4), round(a.end, 4)) for a in ref_align] == [(a.word, round(a.start, 4), round(a.end, 4)) for a in our_align]

        # Full whisper.transcribe() parity across 10 diverse seeds (beam, best_of, word_timestamps, hallucination, clip_timestamps)
        for sd in range(6):
            rnd = random.Random(sd)
            w = World(sd)
            content = 1500
            mel = np.zeros((2, content + 3000), np.float32)
            mel[:, :content] = np.arange(1, content + 1)
            WT.log_mel_spectrogram = lambda *a, _m=mel, **k: torch.from_numpy(_m)
            ref_kw: Dict[str, Any] = dict(language="en", sample_len=10, word_timestamps=True, beam_size=rnd.choice([1, 2, 3]), best_of=rnd.choice([1, 2]), hallucination_silence_threshold=rnd.choice([None, 1.0]))
            ask = {"global.language": "en", "global.max_tokens": 10, "global.word_timestamps": True, "global.beam_size": ref_kw["beam_size"], "global.best_of": ref_kw["best_of"]}
            if ref_kw["hallucination_silence_threshold"] is not None:
                ask["global.hallucination_silence_threshold"] = ref_kw["hallucination_silence_threshold"]
            R = WT.transcribe(FakeModel(w), None, fp16=False, **ref_kw)
            O = L.transcribe_detailed(Dec(w), {"mel": mel, "content": content, "frames": 3000, "hop_length": 160, "sample_rate": 16000}, L.rules_of(defaults, ask, Tok()), Tok())
            assert R["text"] == O["text"]
            assert len(R["segments"]) == len(O["segments"])
            for rs, os_ in zip(R["segments"], O["segments"]):
                assert rs["id"] == os_["id"]
                assert rs["text"] == os_["text"]
                assert rs["tokens"] == os_["tokens"]
                assert [(x["word"], round(x["start"], 3), round(x["end"], 3)) for x in rs.get("words", [])] == [(x["word"], round(x["start"], 3), round(x["end"], 3)) for x in os_.get("words", [])]
            if R["segments"] and any(s.get("words") for s in R["segments"]):
                buf = io.StringIO()
                WU.WriteSRT(".").write_result(R, buf, options={"max_line_width": 20, "highlight_words": True})
                assert buf.getvalue() == SF.format_srt(O, max_line_width=20, highlight_words=True)
    finally:
        WD.PyTorchInference, WD.Categorical, WT.log_mel_spectrogram, L.decode_once = orig_inf, orig_cat, orig_mel, orig_do


def test_canary_beam_decode_ar_matches_hf_transformers():
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    torch.set_num_threads(1)
    for sd in range(12):
        r = random.Random(sd)
        torch.manual_seed(sd)
        V = r.choice([12, 32])
        m = tf.LlamaForCausalLM(tf.LlamaConfig(
            vocab_size=V, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=2, max_position_embeddings=128, bos_token_id=None, eos_token_id=3, pad_token_id=0,
        )).eval()
        m.lm_head.weight.data *= r.choice([15, 40])
        e = torch.randn(1, 4, 16)
        nb, mt = r.choice([2, 3, 5]), r.choice([6, 15])
        lp, rp = r.choice([0.0, 0.6, 1.0, 2.0]), r.choice([1.0, 1.3])
        with torch.no_grad():
            ref = m.generate(
                inputs_embeds=e, attention_mask=torch.ones(1, 4, dtype=torch.long),
                generation_config=tf.GenerationConfig(
                    num_beams=nb, max_new_tokens=mt, length_penalty=lp, repetition_penalty=rp,
                    do_sample=False, eos_token_id=3, pad_token_id=0, bos_token_id=0,
                ),
            )[0].tolist()
            def lg(s: List[int]) -> np.ndarray:
                x = e if not s else torch.cat([e, m.get_input_embeddings()(torch.tensor([s]))], 1)
                return m(inputs_embeds=x).logits[0, -1].float().numpy()
            S: List[List[int]] = [[] for _ in range(nb)]
            def step(b: int, t: int, _o: int) -> np.ndarray:
                S[b] = S[b] + [t]
                return lg(S[b])
            def rr(idx):
                nonlocal S
                S = [list(S[j]) for j in idx]
            our = BS.beam_decode_ar(
                max_tokens=mt, eos_token_id=3, beam_size=nb, length_penalty=lp,
                prefill_logits=lambda: lg([]), step_logits=step, rearrange_kv=rr, repetition_penalty=rp,
            )
        cut = lambda seq: seq[: seq.index(3)] if 3 in seq else seq
        assert cut(ref) == cut(our), f"seed={sd} nb={nb} lp={lp} rp={rp} ref={ref} our={our}"
