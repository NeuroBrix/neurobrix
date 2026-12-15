"""Card-less zero-Torch unit tests for Universal Audio/Speech Bricks (Lot B)."""
import wave

import numpy as np
import pytest

from neurobrix.cli import create_parser
from neurobrix.cli.utils import UNREAD_FLAGS
from neurobrix.core.flow import audio_utils as AU
from neurobrix.core.flow.speech_cfm import extract_reference_mel_np, reference_audio_encoder_slots
from neurobrix.core.module.audio.stt_longform import (
    refuse_unsupported_stt_language_task,
    whisper_forced_map,
)


class _StubTokenizer:
    def __init__(self, vocab=None, chat_template=None):
        self._vocab = dict(vocab or {})
        self.chat_template = chat_template
        self.unk_token_id = 0

    def token_to_id(self, tok):
        return self._vocab.get(tok, -1)

    def encode(self, text, add_special_tokens=True):
        # Deterministic ASCII byte-sum ids for card-less assertions
        return [100 + (ord(c) % 50) for c in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)


# ---------------------------------------------------------------------------
# Brick B1: STT --language / --task & free user prompt on audio_llm
# ---------------------------------------------------------------------------

def test_cli_parses_language_task_voice_and_reference_audio():
    parser = create_parser()
    args = parser.parse_args([
        "run", "--model", "demo", "--audio", "a.wav",
        "--language", "fr", "--task", "translate",
        "--voice", "tara", "--reference-audio", "ref.wav",
    ])
    assert args.language == "fr"
    assert args.task == "translate"
    assert args.speaker == "tara"
    assert args.reference_audio == "ref.wav"
    assert "reference_audio" not in UNREAD_FLAGS


def test_whisper_forced_map_resolves_language_task_and_auto():
    tok = _StubTokenizer({
        "<|en|>": 50259,
        "<|fr|>": 50265,
        "<|transcribe|>": 50359,
        "<|translate|>": 50358,
    })
    defaults = {
        "forced_decoder_ids": [[1, 50259], [2, 50359], [3, 50363]],
        "no_timestamps_token_id": 50363,
    }
    ts_ids = (50363, 50364)

    # Default unchanged
    assert whisper_forced_map(defaults, ts_ids, timestamps=False, tokenizer=tok) == {1: 50259, 2: 50359, 3: 50363}

    # Dynamic language + task translate
    fm = whisper_forced_map(defaults, ts_ids, timestamps=False, language="fr", task="translate", tokenizer=tok)
    assert fm[1] == 50265
    assert fm[2] == 50358

    # language=auto omits forced position 1 so decoder predicts language
    fm_auto = whisper_forced_map(defaults, ts_ids, timestamps=False, language="auto", task="transcribe", tokenizer=tok)
    assert 1 not in fm_auto
    assert fm_auto[2] == 50359

    # Refuses unsupported language by name
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        whisper_forced_map(defaults, ts_ids, timestamps=False, language="zz", tokenizer=tok)

    # Refuses monolingual container when --language or --task translate requested
    mono_defaults = {}
    mono_tok = _StubTokenizer({})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        whisper_forced_map(mono_defaults, None, timestamps=False, language="fr", tokenizer=mono_tok)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        whisper_forced_map(mono_defaults, None, timestamps=False, task="translate", tokenizer=mono_tok)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        refuse_unsupported_stt_language_task({"global.language": "fr"}, {}, "rnnt (triton)")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        refuse_unsupported_stt_language_task({"global.task": "translate"}, {}, "rnnt (compiled)")
    # Transcribe without language is allowed on monolingual RNNT
    refuse_unsupported_stt_language_task({"global.task": "transcribe"}, {}, "rnnt (triton)")


def test_resolve_audio_llm_prompt_ids_default_and_custom():
    tok = _StubTokenizer(chat_template="stub")
    defaults = {
        "stt_prefix_ids": [1, 2],
        "stt_suffix_ids": [3, 4],
        "default_prompt": "Transcribe.",
    }
    # No custom prompt -> exact embedded stt_prefix_ids / stt_suffix_ids
    assert AU.resolve_audio_llm_prompt_ids({}, defaults, tok) == ([1, 2], [3, 4])
    assert AU.resolve_audio_llm_prompt_ids({"global.prompt": "Transcribe."}, defaults, tok) == ([1, 2], [3, 4])

    # Custom prompt encodes user prompt into suffix_ids (not frozen [3, 4])
    pre, suf = AU.resolve_audio_llm_prompt_ids(
        {"global.prompt": "Summarize in French", "global.system": "Be brief"},
        defaults,
        tok,
    )
    assert pre[:2] == [1, 2]
    assert len(pre) > 2
    assert suf != [3, 4] and len(suf) > 0

    # Container declaring audio_prompt_template splits around {audio}
    tpl_defaults = dict(defaults, audio_prompt_template="SYS:{system}|A:{audio}|Q:{prompt}")
    pre2, suf2 = AU.resolve_audio_llm_prompt_ids(
        {"global.prompt": "Who speaks?", "global.system": "Expert"},
        tpl_defaults,
        tok,
    )
    assert pre2 == tok.encode("SYS:Expert|A:", add_special_tokens=False)
    assert suf2 == tok.encode("|Q:Who speaks?", add_special_tokens=False)

    # Container declaring audio_placeholder uses chat_template
    chat_defaults = dict(defaults, audio_placeholder="<AUDIO>")
    pre3, suf3 = AU.resolve_audio_llm_prompt_ids({"global.prompt": "Explain"}, chat_defaults, tok)
    assert pre3 == tok.encode("<user>", add_special_tokens=False)
    assert suf3 == tok.encode("\nExplain</user><assistant>", add_special_tokens=False)

    # Refuses custom prompt without tokenizer
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        AU.resolve_audio_llm_prompt_ids({"global.prompt": "Summarize"}, defaults, None)


# ---------------------------------------------------------------------------
# Brick B2a: Universal Voice Selection ({voice}, speaker_tag_template, voices)
# ---------------------------------------------------------------------------

def test_apply_tts_template_with_voice_and_validation():
    defaults = {
        "voices": ["tara", "leah", "jess", "leo"],
        "voice": "tara",
    }
    tpl = "<|audio|>{voice}: {text}<|eot_id|>"
    assert AU.apply_tts_template("Hello", tpl, defaults=defaults) == "<|audio|>tara: Hello<|eot_id|>"
    assert AU.apply_tts_template("Hello", tpl, voice="LEO", defaults=defaults) == "<|audio|>leo: Hello<|eot_id|>"
    with pytest.raises(RuntimeError, match="unknown voice"):
        AU.apply_tts_template("Hello", tpl, voice="ghost", defaults=defaults)

    # No default voice + {voice} template -> refuses listing available voices
    with pytest.raises(RuntimeError, match="requires a voice name"):
        AU.apply_tts_template("Hello", tpl, defaults={"voices": ["tara", "leo"]})


def test_dual_ar_prompt_ids_uses_speaker_tag_template_and_voice():
    tok = _StubTokenizer()
    default_ids = AU.dual_ar_prompt_ids([10, 20], bos_id=10, interleave_id=99, tokenizer=tok)
    assert default_ids == [99] + tok.encode("<|speaker:0|>") + [20]

    custom_ids = AU.dual_ar_prompt_ids(
        [10, 20], bos_id=10, interleave_id=99, tokenizer=tok,
        voice="2", defaults={"speaker_tag_template": "<|speaker:{voice}|>"},
    )
    assert custom_ids == [99] + tok.encode("<|speaker:2|>") + [20]


def test_voice_listing_and_voices_to_choose_for_prompt_voiced_containers(tmp_path):
    defaults = {"voices": ["tara", "leo"], "voice": "tara"}
    listing = AU.voice_listing(tmp_path, defaults)
    assert listing == {"default": "tara", "voices": [{"id": "tara"}, {"id": "leo"}]}
    assert AU.voices_to_choose(tmp_path, defaults) == []
    assert AU.voices_to_choose(tmp_path, {"voices": ["tara", "leo"]}) == ["tara", "leo"]


# ---------------------------------------------------------------------------
# Brick B2b: Runtime --reference-audio Voice Cloning & Capability Gates
# ---------------------------------------------------------------------------

def test_reference_audio_capability_gates():
    clip_defaults = {"voice": {"reference_clip_required": True}}
    # Without --reference-audio: refused
    with pytest.raises(RuntimeError, match="pass --reference-audio"):
        AU.refuse_without_reference_clip(clip_defaults, resolved={})
    # With --reference-audio: allowed past the missing-clip gate
    AU.refuse_without_reference_clip(clip_defaults, resolved={"global.reference_audio": "ref.wav"})

    # Preset-only TTS refuses --reference-audio pointing to --voice / --speaker
    with pytest.raises(RuntimeError, match="--voice / --speaker"):
        AU.refuse_reference_audio_on_preset_only({"global.reference_audio": "ref.wav"}, "audio TTS (triton)")

    # Dual-AR / NTD capability gate refuses when encoder or conditioning contract absent
    with pytest.raises(RuntimeError, match="codec.encoder"):
        AU.check_reference_audio_component(
            {"global.reference_audio": "ref.wav"},
            available_components={"model", "codec.decoder"},
            required_components=("codec.encoder",),
            flow_name="dual_ar (triton)",
            topology={},
        )
    # Succeeds when both encoder component and reference_audio conditioning contract exist
    res = AU.check_reference_audio_component(
        {"global.reference_audio": "ref.wav"},
        available_components={"model", "codec.encoder"},
        required_components=("codec.encoder",),
        flow_name="dual_ar (triton)",
        topology={"flow": {"reference_audio": {"conditioning_input": "ref_codes"}}},
    )
    assert res == ("ref.wav", "codec.encoder")


def test_speech_cfm_reference_audio_encoder_and_mel_extraction(tmp_path):
    # Refuses when container has no speaker_encoder / ve
    with pytest.raises(RuntimeError, match="speaker_encoder"):
        reference_audio_encoder_slots({"flow_encoder": "fe"}, available_components={"fe"})

    # Resolves declared speaker_encoder and optional speech_tokenizer
    slots = reference_audio_encoder_slots(
        {"speaker_encoder": "ve", "speech_tokenizer": "s3"},
        available_components={"ve", "s3", "fe"},
    )
    assert slots == {"speaker_encoder": "ve", "speech_tokenizer": "s3"}

    # Write a real 16 kHz mono WAV and verify mel extraction via mel_dsp
    wav_p = tmp_path / "ref.wav"
    sr = 16000
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False)
    samples = (np.sin(2 * np.pi * 440.0 * t) * 16000).astype(np.int16)
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())

    pcm, pmel = extract_reference_mel_np(str(wav_p), {"ref_sample_rate": 16000, "mel_bins": 80})
    assert pcm.ndim == 1 and pcm.size > 0
    assert pmel.ndim == 2 and pmel.shape[1] == 80 and pmel.shape[0] > 0


def test_whisper_forced_map_reads_wrapped_tokenizer_added_tokens():
    class _Inner:
        def token_to_id(self, tok):
            return {"<|fr|>": 50265, "<|transcribe|>": 50359}.get(tok)

    class _Wrapper:
        def __init__(self):
            self._tokenizer = _Inner()
            self._config = {"added_tokens_decoder": {"50358": {"content": "<|translate|>"}}}

    defaults = {"forced_decoder_ids": [[1, 50259], [2, 50359], [3, 50363]]}
    fm = whisper_forced_map(defaults, (50363, 50364), timestamps=False, language="fr", task="translate", tokenizer=_Wrapper())
    assert fm[1] == 50265
    assert fm[2] == 50358


def test_pytekken_encode_initializes_cache_and_linalg_norm_alias():
    from neurobrix.core.module.tokenizer.tekken_bpe import PyTekken
    from neurobrix.core.aten_names import canonical_aten

    ranks = {bytes([b]): b for b in range(256)}
    tok = PyTekken(ranks, special_tokens=[(0, "<unk>"), (1, "<s>")], pat_str=r".", num_special_tokens=2, vocab_size=258)
    ids = tok.encode("hi")
    assert ids == [2 + ord("h"), 2 + ord("i")]
    assert canonical_aten("linalg_norm") == "linalg_vector_norm"


def test_apply_tts_template_refuses_explicit_voice_without_container_declaration():
    from neurobrix.core.flow.audio_utils import apply_tts_template
    # Container with no {voice} slot and no voices list (e.g. legacy Orpheus build)
    assert apply_tts_template("Hello", "<|audio|>{text}<|eot_id|>", voice=None, defaults={}) == "<|audio|>Hello<|eot_id|>"
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        apply_tts_template("Hello", "<|audio|>{text}<|eot_id|>", voice="nosuchvoice", defaults={})
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        apply_tts_template("Hello", "<|audio|>{text}<|eot_id|>", voice="tara", defaults={})


def test_extract_graph_audio_input_matches_ve_declared_shape_and_ref_slots_strict(tmp_path):
    import wave
    import numpy as np
    from neurobrix.core.flow.speech_cfm import extract_graph_audio_input, reference_audio_encoder_slots

    # reference_audio_encoder_slots must NOT silently guess undeclared "ve" from executors
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        reference_audio_encoder_slots(
            {"flow_encoder": "s3gen_flow_encoder", "flow_decoder": "s3gen_flow_decoder", "vocoder": "s3gen_vocoder"},
            {"ve", "s3gen_flow_encoder", "s3gen_flow_decoder", "s3gen_vocoder"},
        )

    wav_path = tmp_path / "ref.wav"
    samples = (np.sin(np.linspace(0, 200 * np.pi, 16000)) * 12000).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.tobytes())

    class _FakeVE:
        _dag = {
            "tensors": {
                "input::mels": {
                    "input_name": "mels",
                    "shape": [1, 200, 40],
                    "dtype": "float32",
                    "symbolic_shape": {"dims": [{"type": "symbol", "id": "s0"}, 200, 40]},
                }
            }
        }

    in_name, arr, dt = extract_graph_audio_input(str(wav_path), _FakeVE())
    assert in_name == "mels"
    assert arr.shape == (1, 200, 40)
    assert dt == "float32"


def test_triton_bound_op_linalg_vector_norm_defaults_none_ord_to_l2(monkeypatch):
    import nbxtensor.linalg as _linalg
    from neurobrix.triton.kernels.attribute_bound_ops import bound_op

    seen = {}

    def _fake_vn(x, ord=2.0, dim=None, keepdim=False):
        seen["args"] = (x, ord, dim, keepdim)
        return "ok"

    monkeypatch.setattr(_linalg, "vector_norm", _fake_vn)
    fn = bound_op("linalg_vector_norm", {"args": []})
    assert fn is not None
    assert fn("X", None, [1], True) == "ok"
    assert seen["args"] == ("X", 2.0, [1], True)
    assert fn("X", 1.0, [1], False) == "ok"
    assert seen["args"] == ("X", 1.0, [1], False)
