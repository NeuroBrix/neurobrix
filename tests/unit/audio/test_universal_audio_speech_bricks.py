"""Card-less zero-Torch unit tests for Universal Engine Bricks Lot B (STT, audio_llm, TTS voices, reference-audio gates, linalg_norm)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.flow.audio_utils import (
    apply_tts_template,
    check_reference_audio_component,
    dual_ar_prompt_ids,
    has_reference_audio_cloning,
    resolve_audio_llm_prompt_ids,
)
from neurobrix.core.module.audio.stt_longform import start_tokens


def _write_whisper_tokenizer_dir(tok_dir):
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 50257, "content": "<|endoftext|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 50258, "content": "<|startoftranscript|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 50259, "content": "<|en|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 50265, "content": "<|fr|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 50358, "content": "<|translate|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 50359, "content": "<|transcribe|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "c": 2, "zz": 4},
            "merges": [],
        },
    }
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    from tests.unit.tokenizer_facts import config
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(config(eos_token="<|endoftext|>")), encoding="utf-8")
    return tok_dir


def test_real_hf_tokenizer_whisper_language_task_and_unknown_refusal(tmp_path):
    from neurobrix.core.module.tokenizer.sp_tokenizer import load_tokenizer_from_path

    tok = load_tokenizer_from_path(_write_whisper_tokenizer_dir(tmp_path / "tok"))
    defaults = {"forced_decoder_ids": [[1, 50259], [2, 50359], [3, 50363]], "decoder_start_token_id": 50258,
                "language_tokens": {"en": 50259, "fr": 50265}}

    # Explicit language + translate through real HFTokenizer (special tokens in added_tokens, not vocab)
    assert start_tokens(defaults, 50363, language="fr", task="translate", tokenizer=tok) == ((50258, 50265, 50358), None)

    # --language auto: the language is chosen among the declared ones
    start, among = start_tokens(defaults, 50363, language="auto", task="transcribe", tokenizer=tok)
    assert start[::2] == (50258, 50359) and among == defaults["language_tokens"]

    # --language zz MUST be refused (must NOT fall back to bare vocab subword "zz" -> id 4)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        start_tokens(defaults, 50363, language="zz", task="transcribe", tokenizer=tok)


def test_audio_llm_prompt_ids_preserves_suffix():
    class _Tok:
        def encode(self, text, add_special_tokens=False):
            return [100 + i for i in range(max(1, len(text.split())))]

    defaults = {"stt_prefix_ids": [1, 3, 25], "stt_suffix_ids": [4, 99]}
    # Default transcription keeps container prefix/suffix untouched
    assert resolve_audio_llm_prompt_ids({}, defaults, _Tok()) == ([1, 3, 25], [4, 99])
    # Free user prompt preserves assistant turn suffix on chat-style suffixes
    pre, post = resolve_audio_llm_prompt_ids({"global.prompt": "Summarize this"}, defaults, _Tok())
    assert pre == [1, 3, 25]
    assert post[-2:] == [4, 99] and len(post) > 2
    # On Voxtral-style suffixes ([/INST] + lang:en + [TRANSCRIBE]), keep only the turn-closer [/INST]

    class _VoxTok(_Tok):
        def decode(self, ids, skip_special_tokens=True):
            return "lang:en" if ids == [9909, 1058, 1262, 34] else ""

    vpre, vpost = resolve_audio_llm_prompt_ids(
        {"global.prompt": "Summarize"},
        {"stt_prefix_ids": [1, 3, 25], "stt_suffix_ids": [4, 9909, 1058, 1262, 34]},
        _VoxTok(),
    )
    assert vpre == [1, 3, 25]
    assert vpost[-1:] == [4] and 9909 not in vpost


def test_a_voice_the_model_has_not_is_refused_and_dual_ar_tags_its_speaker():
    # Prompt-voiced container with {voice} and voices list
    defs = {"voices": ["tara", "leo"], "voice": "tara"}
    assert apply_tts_template("Hello", "<|audio|>{voice}: {text}<|eot_id|>", voice="leo", defaults=defs) == "<|audio|>leo: Hello<|eot_id|>"
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        apply_tts_template("Hello", "<|audio|>{voice}: {text}<|eot_id|>", voice="nosuchvoice", defaults=defs)

    # A template with no {voice} is filled with the text alone
    assert apply_tts_template("Hello", "<|audio|>{text}<|eot_id|>", voice=None, defaults={}) == "<|audio|>Hello<|eot_id|>"
    assert apply_tts_template("Hello", None, voice="af_bella", defaults={"voice": "af_heart"}) == "Hello"

    # Dual-AR speaker tag template
    class _FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

    ids = dual_ar_prompt_ids([1, 2, 3], bos_id=1, modality_id=99, tokenizer=_FakeTok(), voice="2", defaults={"speaker_tag_template": "<|speaker:{voice}|>"})
    assert ids[0] == 99 and ids[-2:] == [2, 3]


def test_the_gates_of_a_reference_sound():
    # Single predicate requires BOTH speaker_encoder AND speech_tokenizer in topology.flow.speech.components
    topo_incomplete = {"flow": {"speech": {"components": {"speaker_encoder": "ve"}}}}
    assert has_reference_audio_cloning(topo_incomplete, {"ve"}) is False
    topo_complete = {"flow": {"speech": {"components": {"speaker_encoder": "campplus", "speech_tokenizer": "s3_tok"}}}}
    assert has_reference_audio_cloning(topo_complete, {"campplus", "s3_tok"}) is True

    # An encoder the container holds and the flow does not run is refused; with none declared there is nothing to refuse
    check_reference_audio_component({"global.reference_audio": "a.wav"}, set(), required_components=("codec.encoder",), flow_name="dual_ar")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        check_reference_audio_component({"global.reference_audio": "a.wav"}, {"codec.encoder"}, required_components=("codec.encoder",), flow_name="dual_ar")


def test_pytekken_initializes_its_cache():
    from neurobrix.core.module.tokenizer.tekken_bpe import PyTekken
    # PyTekken.__init__ must initialize _cache for inherited _encode_ordinary
    assert "self._cache" in Path(PyTekken.__init__.__code__.co_filename).read_text(encoding="utf-8")


def test_triton_bound_linalg_norm_allows_vector_and_none_refuses_matrix():
    from neurobrix.triton.kernels.attribute_bound_ops import bound_op

    fn = bound_op("linalg_norm", {})
    assert fn is not None

    class _Arr:
        def __init__(self, shape):
            self.shape = shape
            self.ndim = len(shape)

    # Matrix norms MUST be refused by name (ZERO FALLBACK)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        fn(_Arr((4, 4)), "fro", None, False)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        fn(_Arr((4, 4)), "nuc", None, False)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        fn(_Arr((4, 4)), 2.0, None, False)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        fn(_Arr((2, 4, 4)), 1.0, [1, 2], False)


def test_has_shipped_voicepack_false_without_dir_while_shipped_voices_stays_strict(tmp_path):
    """Prompt-templated TTS containers without modules/voices return False from has_shipped_voicepack,
    while voice-style frontends calling shipped_voices still raise ZERO FALLBACK."""
    import pytest
    from neurobrix.core.flow.audio_utils import has_shipped_voicepack, shipped_voices

    assert has_shipped_voicepack(tmp_path) is False
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        shipped_voices(tmp_path)

    vdir = tmp_path / "modules" / "voices"
    vdir.mkdir(parents=True)
    assert has_shipped_voicepack(tmp_path) is False

    (vdir / "af_heart.pt").write_bytes(b"")
    assert has_shipped_voicepack(tmp_path) is True
    assert shipped_voices(tmp_path)[1] == ["af_heart"]


def _make_no_voicepack_ctx(tmp_path, is_triton: bool):

    class _DummyTokenizer:
        def __init__(self):
            self.seen = []

        def encode(self, text, add_special_tokens=True):
            self.seen.append(text)
            return [1, 2, len(text)]

    tok = _DummyTokenizer()
    vr = SimpleNamespace(resolved={"global.prompt": "Hello world", "global.speaker": "0"})
    pkg = SimpleNamespace(defaults={"tts_prompt_template": "<|speaker:{voice}|>{text}"})
    return tok, SimpleNamespace(
        nbx_path_str=str(tmp_path),
        pkg=pkg,
        variable_resolver=vr,
        modules={"tokenizer": tok},
        primary_device="cpu",
        device="cpu",
        mode="triton" if is_triton else "compiled",
        _is_triton=is_triton,
    )


def test_preprocess_text_input_no_voicepack_dir_triton(tmp_path, monkeypatch):
    """Triton preprocess_text_input works when a TTS container has no modules/voices."""
    import neurobrix.core.runtime.resolution.variable_resolver as vr_mod
    from neurobrix.triton.core.flow.audio_utils import preprocess_text_input as triton_prep

    monkeypatch.setattr(vr_mod, "to_engine_container", lambda arr, mode: arr)
    tok_tr, ctx_tr = _make_no_voicepack_ctx(tmp_path, is_triton=True)
    triton_prep(ctx_tr)
    assert tok_tr.seen == ["<|speaker:0|>Hello world"]
    assert ctx_tr.variable_resolver.resolved["global.input_ids"].shape == (1, 3)


def test_preprocess_text_input_no_voicepack_dir_pytorch(tmp_path, monkeypatch):
    """PyTorch preprocess_text_input works when a TTS container has no modules/voices."""
    import importlib.util
    import pytest

    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed")

    import neurobrix.core.runtime.resolution.variable_resolver as vr_mod
    import torch
    from neurobrix.pytorch.core.flow.audio_utils import preprocess_text_input as pt_prep

    monkeypatch.setattr(vr_mod, "to_engine_container", lambda arr, mode: torch.from_numpy(arr))
    tok_pt, ctx_pt = _make_no_voicepack_ctx(tmp_path, is_triton=False)
    pt_prep(ctx_pt)
    assert tok_pt.seen == ["<|speaker:0|>Hello world"]
    assert ctx_pt.variable_resolver.resolved["global.input_ids"].shape == (1, 3)
