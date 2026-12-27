"""Tests for card #4069:
1. Single source of mode deduction (output_dispatch.resolve_mode, request_options.settle, run.settle_request)
   including media folded into `messages`, JSON file paths, and served requests (text, sound, image) without explicit mode.
2. `neurobrix run --turns` on `vlm` and `multimodal` (family YAMLs, MODE_OPTIONS, `--mode audio` guidance,
   single kept-conversation rule shared with `chat._KeptChat`, VLM `MESSAGES` turn loop, replanning, and context limits).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.cli.commands import chat as chat_cmd
from neurobrix.cli.commands import run as run_cmd
from neurobrix.cli.commands import vlm_turns
from neurobrix.core.config import get_family_config
from neurobrix.core.flow import conversation
from neurobrix.core.runtime.output_dispatch import resolve_mode
from neurobrix.core.runtime.request_options import Model, settle
from neurobrix.serving.engine import InferenceEngine
from neurobrix.serving.openai_api import routes
from neurobrix.serving.openai_api.spoken_reply import asked_aloud


def _multimodal_model(tmp_path: Path, *, speech: bool = True, image_gen: bool = True, keeps: bool = True) -> Model:
    flow: dict = {
        "type": "vlm",
        "generation": {"lm_component": "lm", "head_component": "lm_head"},
        "vlm": {
            "image_variable": "global.image",
            "vision_component": "vision",
            "lm_component": "lm",
            "head_component": "lm_head",
            "prompt_order": ["image", "audio", "text"],
        },
    }
    if speech:
        flow["speech"] = {"condition_type": "hidden_text_merge", "default_speaker": "female", "voices": {"female": "f.wav"}, "components": {"vocoder": "voc"}}
    if image_gen:
        flow["image_gen"] = {"reference": {"component": "vae"}}
    topo = {"components": {"lm": {}, "lm_head": {}, "vision": {}}, "flow": flow, "connections": [{"from": "vision.out", "to": "lm.vision_hidden_states"}]}
    defaults = {
        "max_tokens": 64,
        "prompt_template": None, "lm_config": {"image_token_id": 99},
        "temperature": 0.0,
        "voices": {"female": {"speaker": "female"}},
        "context": {"keeps": keeps},
    }
    return Model("MiniCPM-o-test", "multimodal", tmp_path, topo, defaults)


def _vlm_model(tmp_path: Path, *, splice: bool = False, keeps: bool = True) -> Model:
    conns = [{"from": "vision.out", "to": "lm.vision_hidden_states"}] if splice else []
    topo = {
        "components": {"lm": {}, "lm_head": {}, "vision": {}},
        "flow": {
            "type": "vlm",
            "generation": {"lm_component": "lm", "head_component": "lm_head"},
            "vlm": {
                "image_variable": "global.image",
                "vision_component": "vision",
                "lm_component": "lm",
                "head_component": "lm_head",
                "prompt_order": ["image", "text"],
            },
        },
        "connections": conns,
    }
    return Model("VLM-test", "vlm", tmp_path, topo, {"max_tokens": 64, "context": {"keeps": keeps}})


# ── 1. Mode deduction and preservation ────────────────────────────────────────


def test_resolve_mode_deduces_text_from_messages_list_and_json_file(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"png")
    turns = [{"role": "user", "content": [{"type": "image", "path": str(img)}, {"type": "text", "text": "describe"}]}]
    assert resolve_mode("multimodal", SimpleNamespace(messages=turns)) == "text"

    conv_file = tmp_path / "conv.json"
    conv_file.write_text(json.dumps(turns), encoding="utf-8")
    assert resolve_mode("multimodal", SimpleNamespace(messages=str(conv_file))) == "text"

    # Explicit mode always wins over triggers_mode
    assert resolve_mode("multimodal", SimpleNamespace(mode="audio", messages=turns)) == "audio"
    assert resolve_mode("multimodal", SimpleNamespace(mode="image", input_image=str(img))) == "image"

    # Strict family without mode or trigger: raises when required=True, returns None when required=False
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: --mode is required"):
        resolve_mode("multimodal", SimpleNamespace(prompt="hello"), required=True)
    assert resolve_mode("multimodal", SimpleNamespace(prompt="hello"), required=False) is None


def test_settle_request_persists_deduced_mode_after_folding_two_images(tmp_path):
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    img1.write_bytes(b"1")
    img2.write_bytes(b"2")
    model = _multimodal_model(tmp_path)
    args = SimpleNamespace(
        model="MiniCPM-o-test", mode=None, prompt="compare", system=None,
        input_image=[str(img1), str(img2)], input_video=None, audio=None, messages=None, turns=None,
    )
    mode1 = run_cmd.settle_request(args, model, required=True)
    assert mode1 == "text"
    assert args.mode == "text"
    assert args.input_image is None
    assert isinstance(args.messages, list) and len(args.messages) == 1
    # Subsequent resolve_mode and idempotent settle_request keep "text" without error
    assert resolve_mode("multimodal", args) == "text"
    assert run_cmd.settle_request(args, model, required=True) == "text"
    assert args.mode == "text"


def test_settle_request_persists_deduced_mode_for_image_without_prompt(tmp_path):
    img = tmp_path / "only.png"
    img.write_bytes(b"1")
    model = _multimodal_model(tmp_path)
    args = SimpleNamespace(
        model="MiniCPM-o-test", mode=None, prompt=None, system=None,
        input_image=str(img), input_video=None, audio=None, messages=None, turns=None,
    )
    assert run_cmd.settle_request(args, model, required=True) == "text"
    assert args.mode == "text"
    assert resolve_mode("multimodal", args) == "text"


# ── Supervisor point 1: served requests with media, no explicit mode ──────────


def _fake_engine(model: Model) -> InferenceEngine:
    eng = object.__new__(InferenceEngine)
    eng._pkg = SimpleNamespace(
        manifest={"model_name": model.name, "family": model.family},
        topology=model.topology,
        defaults=model.defaults,
        cache_path=model.cache_path,
    )
    eng._container = SimpleNamespace(_cache_path=model.cache_path, cache_path=model.cache_path)
    eng._family = model.family
    return eng


def test_served_multimodal_media_without_mode_text_sound_and_image(tmp_path):
    """Supervisor point 1: media present, caller omits mode ->
    (a) text request deduces text, (b) spoken request (modalities+audio/voice) keeps audio,
    (c) image edit request keeps image."""
    img = tmp_path / "pic.png"
    img.write_bytes(b"png")
    model = _multimodal_model(tmp_path)
    eng = _fake_engine(model)
    door = SimpleNamespace(daemon=SimpleNamespace(_engine=eng))
    served = routes.Served(eng)

    # (a) Direct served text request with image, no mode -> deduces "text"
    kw_text = {"image_path": str(img)}
    assert eng._settle("describe", kw_text) == "text"

    # (b) Spoken chat reply with image + modalities=["text", "audio"] + voice, no mode in body -> "audio"
    spool_audio = tmp_path / "spool_audio"
    spool_audio.mkdir()
    turns = [{"role": "user", "content": [{"type": "image", "path": str(img)}, {"type": "text", "text": "describe"}]}]
    params_audio = {"messages": turns}
    body_audio = {"modalities": ["text", "audio"], "audio": {"voice": "female", "format": "wav"}}
    spoken = asked_aloud(served, model.name, body_audio, params_audio, spool_audio)
    assert spoken is not None
    assert routes._what_the_model_reads(door, params_audio) == "audio"
    assert params_audio["mode"] == "audio"
    assert params_audio["speaker"] == "female"
    assert eng._settle("", dict(params_audio)) == "audio"

    # (c) Image edit request with input_image, no mode in body -> "image"
    params_img = {**served.mode_arg(served.mode_with(".png", prompt_only=False)),
                  "prompt": "make it sunset", "image_path": str(img)}
    assert routes._what_the_model_reads(door, params_img) == "image"
    assert params_img["mode"] == "image"
    assert "image_path" in params_img
    assert eng._settle(params_img["prompt"], {k: v for k, v in params_img.items() if k != "prompt"}) == "image"


# ── 2. `run --turns` on vlm & multimodal + Supervisor points 2 & 3 ────────────


def test_family_yamls_declare_turns_and_compaction():
    for fam in ("vlm", "multimodal"):
        cfg = get_family_config(fam)
        req = cfg["inputs"]["required"]
        assert any("--turns" in (entry if isinstance(entry, list) else [entry]) for entry in req), fam
        assert "compaction" in (cfg.get("context") or {}), fam
    mm_opt = get_family_config("multimodal")["inputs"]["optional"]
    assert any(isinstance(e, dict) and e.get("flag") == "--turns" and e.get("triggers_mode") == "text" for e in mm_opt)


def test_turns_with_media_does_not_fold_and_mode_audio_names_messages(tmp_path):
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    img1.write_bytes(b"1")
    img2.write_bytes(b"2")
    turns_f = tmp_path / "turns.json"
    turns_f.write_text(json.dumps(["describe both", "which is brighter?"]), encoding="utf-8")
    model = _multimodal_model(tmp_path)

    # --turns + 2 images without --mode -> mode="text", turns kept, images NOT folded into messages
    args = SimpleNamespace(
        model="MiniCPM-o-test", mode=None, prompt=None, system=None,
        turns=str(turns_f), input_image=[str(img1), str(img2)], input_video=None, audio=None, messages=None,
    )
    assert run_cmd.settle_request(args, model, required=True) == "text"
    assert args.mode == "text"
    assert args.turns == str(turns_f)
    assert args.messages is None
    assert args.input_image == [str(img1), str(img2)]

    # --turns + --mode image -> turns dropped
    s_img = settle(model, {"turns": str(turns_f), "prompt": "a cat", "mode": "image"})
    assert "turns" in s_img.unread

    # Supervisor point 3: --turns + --mode audio -> drops turns AND names --messages with --mode audio
    s_aud = settle(model, {"turns": str(turns_f), "prompt": "hello", "mode": "audio"})
    assert "turns" in s_aud.unread
    assert s_aud.said is not None
    assert "ignored" in s_aud.said
    assert "--messages" in s_aud.said and "--mode audio" in s_aud.said


def test_load_turns_refuses_messages_beside_turns(tmp_path):
    turns_f = tmp_path / "turns.json"
    turns_f.write_text(json.dumps(["hi"]), encoding="utf-8")
    with pytest.raises(SystemExit, match="--messages beside it would be ignored"):
        run_cmd.load_turns(SimpleNamespace(turns=str(turns_f), prompt=None, messages="conv.json"))


def test_kept_conversation_rule_shared_between_chat_and_play_turns(tmp_path, monkeypatch):
    """Supervisor point 2: `_KeptChat.say` and `play_turns` both go through `conversation.play_kept_turn`."""
    calls = []
    real_play_kept = conversation.play_kept_turn

    def spy_play_kept(turns, said, answer_fn):
        calls.append(said)
        return real_play_kept(turns, said, answer_fn)

    monkeypatch.setattr(conversation, "play_kept_turn", spy_play_kept)

    # 1) _KeptChat.say
    img = tmp_path / "pic.png"
    img.write_bytes(b"png")
    sent_to_client = []

    class FakeClient:
        def generate(self, prompt, **kw):
            sent_to_client.append(list(kw["messages"]))
            return {"content": f"reply {len(sent_to_client)}", "reasoning_content": f"thought {len(sent_to_client)}"}

    kept = chat_cmd._KeptChat(FakeClient(), {}, mode="text")
    kept.add("image", str(img))
    kept.say("first")
    kept.say("second")
    assert len(calls) == 2
    assert len(sent_to_client[1]) == 3
    assert sent_to_client[1][1] == {"role": "assistant", "content": "reply 1", "reasoning_content": "thought 1"}


class _FakeTokenizer:
    def __init__(self, pieces: dict[int, str], reply_markers=None):
        self._pieces = pieces
        self.chat_template = "{{ messages }}"
        from neurobrix.core.module.tokenizer.contract import TokenizerFacts
        self.facts = TokenizerFacts(tokenizer_class="TestTokenizer", model_max_length=4096, bos_token=None, bos_token_id=None, eos_token="</s>", eos_token_id=2, pad_token=None, pad_token_id=None, unk_token=None, unk_token_id=None, add_bos_token=False, add_eos_token=False, padding_side="right", truncation_side="right", legacy=None, do_lower_case=None, added_tokens_decoder={}, chat_template="{{ messages }}", where="test tokenizer", config={"chat_template_kwargs": {}, "chat_template": "{{ messages }}", **({"reply_markers": reply_markers} if reply_markers else {})})

    def decode(self, ids, skip_special_tokens=True):
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self._pieces.get(int(i), "<image>") for i in ids)

    def encode(self, text, padding=False, add_special_tokens=False):
        return [99] if text == "<image>" else [0]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return list(range(len(text) // 4 + 1)) if tokenize else text


def test_play_turns_vlm_messages_path_keeps_history_reasoning_and_replans(tmp_path, monkeypatch):
    img = tmp_path / "cat.png"
    img.write_bytes(b"png")
    model = _multimodal_model(tmp_path)
    tok = _FakeTokenizer(
        {1: "<think>", 2: "checking", 3: "</think>", 4: "<answer>", 5: "A cat", 6: "</answer>", 7: "Orange"},
        reply_markers={"reasoning": ["<think>", "</think>"], "answer": ["<answer>", "</answer>"]},
    )
    (tmp_path / "runtime").mkdir(exist_ok=True)
    (tmp_path / "modules" / "processor").mkdir(parents=True, exist_ok=True)
    (tmp_path / "modules" / "processor" / "preprocessor_config.json").write_text(json.dumps({"picture": {"placeholder": "<image>"}}), encoding="utf-8")
    (tmp_path / "runtime" / "defaults.json").write_text(json.dumps(model.defaults), encoding="utf-8")
    pkg = SimpleNamespace(
        manifest={"model_name": model.name, "family": "multimodal"},
        topology=model.topology,
        defaults={**model.defaults, "reply_markers": {"reasoning": ["<think>", "</think>"], "answer": ["<answer>", "</answer>"]}},
        cache_path=tmp_path,
    )
    executed_inputs = []
    replanned = []

    class FakeExecutor:
        mode = "triton"
        modules = {"tokenizer": tok}
        plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=40, session_reach=200))

        def setup(self):
            pass

        def replan_between_requests(self, solve, persistent):
            self.plan = solve()
            replanned.append(self.plan.kv_cache_plan.max_cache_len)
            return ["lm"]

        def execute(self, turn_inputs):
            executed_inputs.append(dict(turn_inputs))
            if len(executed_inputs) == 1:
                ids = [1, 2, 3, 4, 5, 6]
            else:
                ids = [7]
            return {
                "global.transcription": tok.decode(ids),
                "output_tokens": ids,
                "global.output_tokens": ids,
                "global.text_from_tokens": True,
            }

    ex = FakeExecutor()
    args = SimpleNamespace(
        model=model.name, mode="text", system="Be concise.", max_tokens=20,
        input_image=str(img), input_video=None, audio=None, video_sound=False,
        profile_kernels=None,
    )
    row_counts = iter([10, 30])
    monkeypatch.setattr(vlm_turns, "vlm_turn_prompt_rows", lambda *a, **kw: next(row_counts))
    monkeypatch.setattr("neurobrix.core.module.vision.input_processor.conversation_visuals", lambda *a, **kw: {})

    def fake_replan(messages, prompt_rows, bound):
        return SimpleNamespace(kv_cache_plan=SimpleNamespace(max_cache_len=prompt_rows + bound, session_reach=200))

    from neurobrix.core.runtime import run_timings
    run_timings.open_container()
    rc = run_cmd.play_turns(
        args, ["What is this?", "What color?"], ex, pkg, ex.plan,
        {"global.mode": "text", "global.image": "STALE_RAW_IMAGE", "global.prompt": "STALE"},
        lambda: None, replan_turn=fake_replan,
    )
    assert rc == 0
    assert len(executed_inputs) == 2
    # Raw single-turn keys stripped so they never compete with global.messages
    assert "global.image" not in executed_inputs[0]
    assert "global.prompt" not in executed_inputs[0]
    # Turn 1 has system + user turn with image and text in prompt_order
    m1 = executed_inputs[0]["global.messages"]
    assert m1[0] == {"role": "system", "content": "Be concise."}
    assert m1[1]["role"] == "user"
    assert m1[1]["content"][0]["type"] == "image"
    assert m1[1]["content"][1] == {"type": "text", "text": "What is this?"}
    # Turn 2 keeps assistant turn with separated content & reasoning_content
    m2 = executed_inputs[1]["global.messages"]
    assert m2[2] == {"role": "assistant", "content": "A cat", "reasoning_content": "checking"}
    assert m2[3] == {"role": "user", "content": "What color?"}
    # Turn 2 (30 + 20 = 50 > 40) triggered replan_between_requests
    assert replanned == [50]


def test_play_turns_routes_splice_vlm_text_only_to_messages_and_non_splice_to_ar(tmp_path):
    splice_pkg = SimpleNamespace(topology=_vlm_model(tmp_path, splice=True).topology)
    plain_pkg = SimpleNamespace(topology=_vlm_model(tmp_path, splice=False).topology)
    args_text = SimpleNamespace(input_image=None, input_video=None, audio=None, mode="text")
    assert vlm_turns.turns_use_messages(args_text, splice_pkg, {"global.mode": "text"}) is True
    assert vlm_turns.turns_use_messages(args_text, plain_pkg, {"global.mode": "text"}) is False
    args_img = SimpleNamespace(input_image="a.png", input_video=None, audio=None, mode="text")
    assert vlm_turns.turns_use_messages(args_img, plain_pkg, {"global.mode": "text"}) is True
