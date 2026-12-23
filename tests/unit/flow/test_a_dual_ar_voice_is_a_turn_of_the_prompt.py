"""A dual-AR model speaks in the voice of a recording the request gives with its words (contract 2.6 `flow.dual_ar`,
amendment 25): the recording becomes codes by the container's own encoder, and one turn of the prompt before the text.

The expected grids are the creator's construction written out (fish-speech@d3df5050 inference.py:414-453,
content_sequence.py:140-152 and 277-292). Before, both flows refused the recording by name.
"""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile

from neurobrix import branch_door
from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.flow import dual_ar as D
from neurobrix.core.flow.audio_utils import has_reference_audio_cloning
from neurobrix.core.runtime.request_options import MissingInput, Model, refuse_a_missing_input, settle
from tests.unit.sound_facts import loading, sinc

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
MODALITY, STOP, BEGIN, FRAME = 80, 90, 100, 8
#: a character is its place in the alphabet; the speaker tag is one token
TAG = "<|speaker:0|>"
CODES = np.array([[[3, 1, 2]] + [[10 * r, 10 * r + 1, 10 * r + 2] for r in range(1, 3)]]).reshape(1, 3, 3)


class _Tokenizer:
    facts = SimpleNamespace(bos_token_id=None)

    def encode(self, text, add_special_tokens=False, padding=False):
        tagged = text.startswith(TAG)
        return [70] * tagged + [ord(c) - 96 for c in text[len(TAG) * tagged:]]


def _topology(**reference):
    facts = {"component": "codec.encoder", "sound_loading": loading(sinc()), "frame_samples": FRAME, "max_frames": 3,
             "end_id": 91, **reference}
    return {"flow": {"type": "dual_ar", "audio": {"stages": [{"component": "model", "execution": "dual_ar"},
                                                             {"component": "codec.decoder", "execution": "forward"}]},
                     "dual_ar": {"semantic_begin_id": BEGIN, "modality_id": MODALITY, "max_prompt_tokens": 40,
                                 "reference": {k: v for k, v in facts.items() if v is not None}}},
            "components": {c: {} for c in ("model", "model.fast", "codec.encoder", "codec.quantizer", "codec.decoder")}}


DEFAULTS = {"sample_rate": 16000, "speaker_tag_template": TAG, "stop_token_ids": [STOP], "max_tokens": 4, "temperature": 0.0,
            "top_p": 1.0, "repetition_penalty": 1.0, "repetition_window": 4, "codebook_size": 10, "residual_codebook_size": 8}
ENCODER = {"input_tensor_ids": ["x"], "tensors": {"x": {"input_name": "x", "shape": [1, 1, FRAME], "dtype": "float32"}}}


def _voice(tmp_path, samples=17, rate=16000):
    path = tmp_path / "voice.wav"
    soundfile.write(path, np.linspace(0.1, 0.9, samples, dtype=np.float32), rate, subtype="FLOAT")
    return str(path)


def _said(*ids):
    return [[i, 0, 0, 0] for i in ids]


VOICE_TURN = (_said(70, 3, 4) + [[BEGIN + 3, 3, 10, 20], [BEGIN + 1, 1, 11, 21], [BEGIN + 2, 2, 12, 22]] + _said(91))
TEXT_TURN = _said(70, 1, 2)


def _run(branch, monkeypatch, request, persistent=False, topology=None):
    """Both flows from the request to the sound, with executors that keep what they are fed."""
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    if branch == "pytorch":
        torch = pytest.importorskip("torch")
        module, Engine = importlib.import_module("neurobrix.pytorch.core.flow.dual_ar"), "DualAREngine"
        tensor = lambda a: torch.from_numpy(np.asarray(a))
    else:
        from nbxtensor import Tensor
        module, Engine = importlib.import_module("neurobrix.triton.flow.dual_ar"), "TritonDualAREngine"
        placed = Tensor.from_numpy
        monkeypatch.setattr(Tensor, "from_numpy", staticmethod(lambda a, device="cpu", **k: placed(a, device=device, **k)))
        tensor = lambda a: Tensor.from_numpy(np.ascontiguousarray(a))
        monkeypatch.setattr(module._nbx_device, "select", lambda *_: None)
    monkeypatch.setattr(module, "release_flow_memory", lambda *_: None)
    fed, order = {}, []

    def executor(name, answer, dag=None):
        def run(inputs):
            order.append(name)
            fed.setdefault(name, []).append({k: np.asarray(v.numpy()) for k, v in inputs.items()})
            return answer(fed[name])
        return SimpleNamespace(run=run, _dag=dag or {"tensors": {}, "ops": {}}, device="cpu")

    def slow(calls):
        positions = calls[-1]["inp"].shape[2]
        logits = np.full((1, positions, 120), -9.0, np.float32)
        logits[0, -1, STOP if len(calls) > 1 else BEGIN + 5] = 9.0
        return {"logits": tensor(logits), "hidden_states": tensor(np.zeros((1, positions, 2), np.float32))}
    grid = {"tensors": {"inp": {"input_name": "inp", "shape": [1, 4, 7]}}, "ops": {}, "input_tensor_ids": ["inp"]}
    executors = {"codec.encoder": executor("codec.encoder", lambda calls: {"codes": tensor(CODES + len(calls) - 1)}, ENCODER),
                 "model": executor("model", slow, grid),
                 "model.fast": executor("model.fast", lambda _: {"output": tensor(np.zeros((1, 3, 8), np.float32))}),
                 "codec.quantizer": executor("codec.quantizer", lambda _: {"output": tensor(np.zeros((1, 2, 1), np.float32))})}
    resolved = {"global.prompt": "ab", "global.seed": 1, **request}
    ctx = SimpleNamespace(pkg=SimpleNamespace(topology=topology or _topology(), defaults=DEFAULTS), executors=executors,
                          modules={"tokenizer": _Tokenizer()}, variable_resolver=SimpleNamespace(resolved=resolved, resolve_all=lambda: resolved),
                          primary_device="cpu", persistent_mode=persistent, mode="triton" if branch == "triton" else "compiled", plan=None)
    flow = object.__new__(getattr(module, Engine))
    flow.ctx = ctx
    monkeypatch.setenv("NBX_KV_RECOMPUTE", "1")
    monkeypatch.setattr(module, "facts_of", lambda tok, where: tok.facts, raising=False)
    monkeypatch.setattr("neurobrix.core.module.tokenizer.contract.facts_of", lambda tok, where: tok.facts)
    flow._ensure_weights_loaded = lambda c: order.append(f"+{c}")
    flow._unload_component_weights = lambda c: order.append(f"-{c}")
    flow._execute_component = lambda *_: resolved.__setitem__("codec.decoder.output_0", "the sound")
    flow.execute()
    assert resolved["global.output_audio"] == "the sound"
    return fed, order


@BRANCHES
def test_the_voice_is_encoded_first_and_its_turn_precedes_the_text(branch, tmp_path, monkeypatch):
    fed, order = _run(branch, monkeypatch, {"global.reference_audio": _voice(tmp_path), "global.reference_text": "cd"})
    heard = fed["codec.encoder"][0]["x"]
    assert heard.shape == (1, 1, 24) and heard.dtype == np.float32
    assert np.array_equal(heard[0, 0, :17], np.linspace(0.1, 0.9, 17, dtype=np.float32)) and not heard[0, 0, 17:].any()
    assert fed["model"][0]["inp"][0].T.tolist() == _said(MODALITY) + VOICE_TURN + TEXT_TURN
    assert fed["model"][1]["inp"][0].T.tolist()[:-1] == _said(MODALITY) + VOICE_TURN + TEXT_TURN
    assert order[:4] == ["+codec.encoder", "codec.encoder", "-codec.encoder", "+model"]


@BRANCHES
def test_each_recording_is_a_turn_before_the_text_in_the_order_given(branch, tmp_path, monkeypatch):
    """fish-speech@d3df5050 inference.py:414-453: one turn a recording, each with its own words and its own codes."""
    (tmp_path / "two").mkdir()
    first, second = _voice(tmp_path), _voice(tmp_path / "two", samples=9)
    fed, order = _run(branch, monkeypatch, {"global.reference_audio": [first, second], "global.reference_text": ["cd", "e"]})
    assert [heard["x"].shape for heard in fed["codec.encoder"]] == [(1, 1, 24), (1, 1, 16)]
    other = _said(70, 5) + [[BEGIN + 4, 4, 11, 21], [BEGIN + 2, 2, 12, 22], [BEGIN + 3, 3, 13, 23]] + _said(91)
    assert fed["model"][0]["inp"][0].T.tolist() == _said(MODALITY) + VOICE_TURN + other + TEXT_TURN
    assert order.count("+codec.encoder") == order.count("-codec.encoder") == 1, "the encoder is loaded once for them all"


@BRANCHES
def test_a_kept_encoder_stays_loaded_and_no_voice_is_today_s_prompt(branch, tmp_path, monkeypatch):
    _, order = _run(branch, monkeypatch, {"global.reference_audio": _voice(tmp_path), "global.reference_text": "cd"}, True)
    assert "codec.encoder" in order and "-codec.encoder" not in order
    fed, order = _run(branch, monkeypatch, {})
    assert "codec.encoder" not in fed and fed["model"][0]["inp"][0].T.tolist() == _said(MODALITY) + TEXT_TURN


@BRANCHES
@pytest.mark.parametrize("asked", [None, 6])
def test_a_plan_is_made_at_the_prompt_the_slow_model_reads_its_voice_included(asked, branch, tmp_path, monkeypatch):
    """The plan priced the prefill at the package's margin and the cache without the voice, whatever its length."""
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    from neurobrix.core.runtime import prompt_length
    root, topology = tmp_path / "container", _topology()
    topology["flow"]["generation"] = {"lm_component": "model", "head_component": None}
    for name, value in {"topology.json": topology, "runtime/defaults.json": DEFAULTS}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(json.dumps(value))
    monkeypatch.setattr(prompt_length, "container_tokenizer", lambda _root: _Tokenizer())
    monkeypatch.setattr("neurobrix.cli.commands.run.planned_size", lambda *_a: (None, None))
    voice = ["--reference-audio", _voice(tmp_path), "--reference-text", "cd"]
    for given in ([], voice):
        words = ["run", "--model", "m", "--prompt", "ab", *given, *(["--max-tokens", str(asked)] if asked else [])]
        request = {} if not given else {"global.reference_audio": given[1], "global.reference_text": "cd"}
        read = _run(branch, monkeypatch, request)[0]["model"][0]["inp"].shape[2]
        planned = request_input_config(create_parser().parse_args(words), {"model_name": "m", "family": "tts", "modules": {"tokenizer": {}}}, "tts", root)
        assert type(planned).__module__.startswith(f"neurobrix.{branch}.")
        assert read == planned.seq_len == (11 if given else 4)
        assert planned.flow.prompt_prefill_length("model", planned) == read
        assert planned.max_tokens == (asked or DEFAULTS["max_tokens"]) + read


def test_a_model_that_draws_to_its_window_states_no_bound_of_its_cache():
    from neurobrix.cli.commands.run import request_decode_bound
    flow = SimpleNamespace(flow={"type": "dual_ar"})
    assert request_decode_bound(SimpleNamespace(max_tokens=None), {"max_tokens": None}, flow, "audio", 11) is None


def _ctx(topology=None, resolved=None, executors=("codec.encoder",)):
    return SimpleNamespace(pkg=SimpleNamespace(topology=topology or _topology(), defaults=DEFAULTS),
                           executors={c: SimpleNamespace(_dag=ENCODER) for c in executors},
                           modules={"tokenizer": _Tokenizer()}, variable_resolver=SimpleNamespace(resolved=resolved or {}))


def test_several_voices_are_turns_in_their_order():
    one, two = D.ReferenceTurn("c", np.array([[4], [5], [6]])), D.ReferenceTurn("d", np.array([[7], [8], [9]]))
    assert D.prompt_columns(_ctx(), [MODALITY, 70, 1], [one, two], 3, BEGIN) == (
        _said(MODALITY, 70, 3) + [[BEGIN + 4, 4, 5, 6]] + _said(91, 70, 4) + [[BEGIN + 7, 7, 8, 9]] + _said(91, 70, 1))


@pytest.mark.parametrize("given, flag", [({"global.reference_audio": "v.wav"}, "--reference-text"),
                                         ({"global.reference_text": "cd"}, "--reference-audio")])
def test_half_a_voice_is_refused_by_the_name_of_the_other_half(given, flag):
    with pytest.raises(MissingInput, match=f"pass {flag}") as missing:
        D.reference_turns(_ctx(resolved=given), None)
    assert missing.value.flag == flag


def test_a_sound_of_whole_frames_gets_no_zero_and_one_too_long_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    assert D.reference_sound(_voice(tmp_path, 24), _topology(), DEFAULTS).shape == (1, 1, 24)
    with pytest.raises(RuntimeError, match="4 code frames; this model's encoder reads 3 at most"):
        D.reference_sound(_voice(tmp_path, 25), _topology(), DEFAULTS)


def test_the_sound_is_brought_to_the_model_s_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    assert D.reference_sound(_voice(tmp_path, 10, 8000), _topology(), DEFAULTS).shape == (1, 1, 24)


def test_a_prompt_past_the_model_s_bound_is_refused_with_its_voice():
    topology = _topology()
    topology["flow"]["dual_ar"]["max_prompt_tokens"] = 6
    ids = [MODALITY, 70, 1]
    turn = D.ReferenceTurn("", np.array([[4], [5], [6]]))
    assert len(D.prompt_columns(_ctx(topology), ids, [turn], 3, BEGIN)) == 6
    with pytest.raises(RuntimeError, match="holds 7 positions.*takes 6 at most"):
        D.prompt_columns(_ctx(topology), ids + [2], [turn], 3, BEGIN)


def test_codes_of_another_grid_are_refused():
    with pytest.raises(ContractRefusal, match="gave 2 codebooks and the slow model's grid carries 3"):
        D.prompt_columns(_ctx(), [MODALITY], [D.ReferenceTurn("c", np.zeros((2, 1), int))], 3, BEGIN)


@pytest.mark.parametrize("key", ["component", "sound_loading", "frame_samples", "max_frames", "end_id"])
def test_a_missing_fact_of_the_reference_is_refused_by_name(key, tmp_path, monkeypatch):
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton"])
    ctx = _ctx(_topology(**{key: None}), {"global.reference_audio": _voice(tmp_path), "global.reference_text": "cd"})
    with pytest.raises(ContractRefusal, match=key):
        D.prompt_columns(ctx, [MODALITY], D.reference_turns(ctx, lambda *_: [CODES]), 3, BEGIN)


def test_the_encoder_the_container_does_not_hold_and_a_missing_bound_are_refused(tmp_path):
    ctx = _ctx(resolved={"global.reference_audio": _voice(tmp_path), "global.reference_text": "cd"}, executors=())
    with pytest.raises(ContractRefusal, match="names 'codec.encoder'"):
        D.reference_turns(ctx, None)
    topology = _topology()
    del topology["flow"]["dual_ar"]["max_prompt_tokens"]
    with pytest.raises(ContractRefusal, match="max_prompt_tokens"):
        D.prompt_columns(_ctx(topology), [MODALITY], [], 3, BEGIN)


def test_the_two_options_are_read_where_the_container_can_imitate(tmp_path):
    topology, asked = _topology(), {"prompt": "ab", "reference_audio": "v.wav", "reference_text": "cd"}
    model = Model("s", "tts", tmp_path, topology, DEFAULTS)
    assert settle(model, asked).unread == () and has_reference_audio_cloning(topology, topology["components"])
    refuse_a_missing_input(model, asked, None)
    refuse_a_missing_input(model, {"prompt": "ab"}, None)
    with pytest.raises(MissingInput, match="--reference-text"):
        refuse_a_missing_input(model, {"prompt": "ab", "reference_audio": "v.wav"}, None)
    del topology["components"]["codec.encoder"]
    assert settle(model, asked).unread == ("reference_audio", "reference_text")
    assert not has_reference_audio_cloning(topology, topology["components"])
    other = Model("k", "tts", tmp_path, {"components": {"ve": {}, "tok": {}}, "flow": {
        "type": "tts_llm", "speech": {"components": {"speaker_encoder": "ve", "speech_tokenizer": "tok"}}}}, {})
    assert settle(other, asked).unread == ("reference_text",)      # it imitates the sound alone


@BRANCHES
def test_the_plan_sizes_the_encoder_at_the_voice(branch, tmp_path, monkeypatch):
    import json
    if branch == "pytorch":
        pytest.importorskip("torch")
    monkeypatch.setattr(branch_door, "_CHOSEN", [branch])
    for place, member in (("components/codec.encoder/graph.json", ENCODER), ("runtime/defaults.json", DEFAULTS)):
        (tmp_path / place).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / place).write_text(json.dumps(member))
    Bindings = importlib.import_module(f"neurobrix.{branch}.prism.flow_bindings").FlowBindings
    of = Bindings(_topology(), tmp_path, "s", voice={"global.reference_audio": _voice(tmp_path), "global.reference_text": "words"})
    assert of.sound_inputs("codec.encoder") == {"x": (1, 1, 24)} and of.sound_inputs("model") == {}
    assert Bindings(_topology(), tmp_path, "s").sound_inputs("codec.encoder") == {}


#: fish-speech@d3df5050 tokenizer.py:12-23, as s1-mini's container carries it (contract 2.3, amendment 39)
FISH = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|\p{P}|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+"
        r"|\s+(\?!\S)|\s+")


def _tiktoken(folder, ranks, **facts):
    """The tokenizer of a container whose merges are `ranks`."""
    from base64 import b64encode
    from neurobrix.core.module.tokenizer.sp_tokenizer import load_tokenizer_from_path
    from tests.unit.tokenizer_facts import config
    (folder / "tokenizer.tiktoken").write_text("".join(f"{b64encode(k).decode()} {v}\n" for k, v in ranks.items()))
    (folder / "tokenizer_config.json").write_text(json.dumps(config(tokenizer_class="TiktokenTokenizer", **facts)))
    return load_tokenizer_from_path(folder)


def test_the_text_is_cut_by_the_pattern_the_container_carries(tmp_path):
    """The creator's: a punctuation mark is a chunk of its own, a run of blanks one chunk."""
    ranks = {bytes([i]): i for i in range(256)}
    ranks.update({b"?!": 300, b"  ": 301, b" a": 302, b"'c": 303, b"\n\n": 304})
    encode = lambda text: _tiktoken(tmp_path, ranks, split_pattern=FISH).encode(text, add_special_tokens=False)
    assert encode("?!") == [63, 33] and encode("  a") == [301, 97] and encode(" a") == [302]
    assert encode("o'c") == [111, 39, 99] and encode("a\n\n") == [97, 304]
    assert _tiktoken(tmp_path, ranks, split_pattern=r"\S+|\s+").encode("?!", add_special_tokens=False) == [300]


@pytest.mark.parametrize("facts", [{}, {"split_pattern": None}], ids=["absent", "null"])
def test_a_tiktoken_vocabulary_without_its_pattern_is_refused(facts, tmp_path):
    with pytest.raises(ContractRefusal, match="'split_pattern'"):
        _tiktoken(tmp_path, {b"a": 0}, **facts)
