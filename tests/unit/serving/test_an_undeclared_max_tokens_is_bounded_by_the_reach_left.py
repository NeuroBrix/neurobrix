"""A served generation whose request and container declare no max_tokens is bounded by the session's reach left
after the prompt (Devstral, Qwen3.8): neither refused nor given an engine number (orchestrator 23/11 09:19)."""
import pytest

from neurobrix.core.runtime.prompt_length import ContextLengthExceeded, decode_bound


def test_a_declared_bound_is_kept():
    assert decode_bound(100, 4096, "the card", 256) == 256


def test_a_bound_past_the_reach_left_is_trimmed_to_the_context_end_and_said():
    """The user's value wins up to the context end (red line 9: the engine informs, never refuses): the real prompt
    plus a max_tokens past the reach generates to the end of the context, with a note naming both numbers."""
    from neurobrix.core.runtime.prompt_length import bound_note
    assert decode_bound(100, 4096, "the card", 8000) == 3996
    note = bound_note(100, 4096, "the card", 8000, 3996)
    assert "8000" in note and "3996" in note and "100" in note and "4096" in note, note
    assert bound_note(100, 4096, "the card", 256, 256) is None, "a bound that fits says nothing"
    assert bound_note(100, 4096, "the card", None, 3996) is None, "no asked bound: nothing was trimmed"


def test_no_declared_bound_takes_the_reach_left_after_the_prompt():
    assert decode_bound(100, 4096, "the card") == 3996


def test_a_prompt_that_fills_the_reach_is_refused_by_name():
    with pytest.raises(ContextLengthExceeded, match="leaves none to generate"):
        decode_bound(4096, 4096, "the card")


def test_the_served_engine_supplies_no_number_of_its_own():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[3] / "src/neurobrix/serving/engine.py").read_text()
    body = src.split("def _max_tokens(", 1)[1].split("\n    def ", 1)[0]
    assert "_resolve_runtime" not in body and "default" not in body.replace("defaults", "")


def test_the_served_agent_turn_decodes_the_trimmed_bound_and_carries_the_note():
    """InferenceEngine.complete_turn (the agent path of /v1/chat/completions): a max_tokens past what the real
    rendered prompt leaves of the session's reach is decoded up to the context end — the generation is handed the
    trimmed bound, the result carries it and the note — and a bound that fits carries no note."""
    from types import SimpleNamespace
    from neurobrix.serving.engine import InferenceEngine

    class _Tokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **_):
            return [ord(c) for m in messages for c in m["content"]] + [1]

    engine = InferenceEngine.__new__(InferenceEngine)
    engine.max_context, engine._family, engine._agent_kv = None, "llm", None
    engine._executor = SimpleNamespace(modules={"tokenizer": _Tokenizer()}, kv_tier=None)
    engine._pkg = SimpleNamespace(defaults={"lm_config": {"max_position_embeddings": 64}})
    engine._plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(session_reach=64, max_cache_len=64))
    decoded = []

    def generate(token_ids, decode, kv_session=None, constraint=None):
        decoded.append(engine._decode_bound(decode, len(token_ids), kv_session.ceiling, kv_session.source))
        return {"token_ids": [7] * decoded[-1], "text": "x"}

    engine._generate_from_token_ids = generate
    turn = engine.complete_turn([{"role": "user", "content": "x" * 50}], max_tokens=1000)
    assert decoded == [13] and turn["max_tokens"] == 13, (decoded, turn)
    assert "1000" in turn["note"] and "13 tokens" in turn["note"], turn
    assert "note" not in engine.complete_turn([{"role": "user", "content": "y"}], max_tokens=4)
