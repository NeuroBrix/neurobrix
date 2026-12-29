"""A `generate` params key the engine does not read is refused by name before
any work, and the refusal says what the engine does read (the Dell's decision,
to_mac 2026-10-11 21:12, on the residual named in wire-protocol.md).

Before: `InferenceEngine.generate(**kwargs)` read the keys it knew and
ignored the rest, so a misspelt `step=4` ran at the model's default step
count and answered as if it had been obeyed.

The accepted set is not a list: it is the set of keys `generate` looked at
while it built the model's inputs, so it cannot drift from what is read.
The real `InferenceEngine.generate` runs here on a stand-in executor; no
model is loaded.
"""
from __future__ import annotations

import pytest

from neurobrix.serving.engine import InferenceEngine


class _Reached(Exception):
    """The executor was called: the request passed the refusal."""


class _Executor:
    kv_tier = None          # as RuntimeExecutor: no KV host tier unless serving sets one

    def execute_steps(self, inputs, kv_session=None):      # the engine runs a request as the executor's units
        raise _Reached(inputs)
        yield


def _engine() -> InferenceEngine:
    e = InferenceEngine.__new__(InferenceEngine)
    e._is_loaded, e._device, e._executor, e._family = True, "cpu", _Executor(), "image"
    e._warm_serving = True     # a warm daemon's engine: nothing released after a request (_release_cold_request)
    # what a request needs to run with `run`'s recovery armed (InferenceEngine._execute): the engine, its facts, a plan the
    # executor shares with the daemon
    from types import SimpleNamespace
    e.mode, e.model_name, e._hw_profile, e._input_config, e._growth = "triton", "org/m", None, None, None
    e.max_context = None       # no --max-context: the session holds the plan's whole reach
    e._container = SimpleNamespace(_cache_path="/nonexistent-container")
    e._pkg = SimpleNamespace(manifest={"model_name": "org/m", "family": "image"}, defaults={},
                             topology={"flow": {"type": "iterative_process"}})
    e._plan = e._executor.plan = SimpleNamespace(strategy="single_gpu", primary_device="cpu", loading_mode="eager")
    e._plan_for = lambda asked: None      # the plan of a request's size has its own test (a request of another size)
    return e


@pytest.mark.parametrize("key", ["step", "guidance", "num_inference_steps"])
def test_an_unread_key_is_refused_before_the_model_runs(key):
    with pytest.raises(ValueError) as refused:
        _engine().generate(prompt="a red apple", steps=4, **{key: 1})
    msg = str(refused.value)
    assert msg.startswith(f"params key {key!r} is not read by this engine; it reads: ")
    assert "steps" in msg and "prompt" in msg


def test_every_key_the_engine_reads_is_served():
    read = {"steps": 4, "height": 64, "width": 64, "cfg": 3.0, "temperature": 0.5,
            "repetition_penalty": 1.1, "max_tokens": 8, "chat_mode": False, "mode": "t2i",
            "speaker": "a", "num_frames": 1}              # an option another family reads is dropped, never a refusal
    with pytest.raises(_Reached) as reached:
        _engine().generate(prompt="a red apple", **read)
    inputs = reached.value.args[0]
    assert inputs["global.num_inference_steps"] == 4 and inputs["global.guidance_scale"] == 3.0
    assert "global.speaker" not in inputs and "global.temperature" not in inputs


# chat and complete: the same rule (the Dell, to_mac 2026-10-11 21:16), checked
# before the conversation is touched and before any token is decoded.

class _Session:
    def __init__(self):
        from nbxtensor.memory.kv_session import KVSession
        from neurobrix.serving.session import compaction_policy
        self.user_messages = []
        self.messages = self.user_messages
        self.compact = True
        self.chat_template_kwargs = {}
        self.kv = KVSession(4096, "the stand-in plan")
        self.policy, self.last_compaction = compaction_policy({}, "llm"), None   # ConversationSession's own fields

    def render(self, messages):
        return [1, 2, 3]

    def add_user_message(self, message):
        self.user_messages.append(message)

    def check_fits(self, token_ids, max_tokens):
        pass

    def build_token_ids(self):
        return [1, 2, 3]


class _Tokenizer:
    def apply_chat_template(self, messages, **_):
        return [1, 2, 3]


def _llm_engine(monkeypatch) -> InferenceEngine:
    from types import SimpleNamespace

    import neurobrix.core.config as config
    e = _engine()
    e._family, e._session = "llm", _Session()
    e._executor.modules = {"tokenizer": _Tokenizer()}
    e._pkg = SimpleNamespace(defaults={"max_tokens": 8, "context": {"keeps": True}})   # a container keeping a chat
    e._plan = e._executor.plan = SimpleNamespace(kv_cache_plan=SimpleNamespace(session_reach=4096, max_cache_len=4096),
                                                 strategy="single_gpu", primary_device="cpu", loading_mode="eager")
    e._agent_kv = None
    # the stand-in family declares the agent mode, and the real llm family's context block (its compaction policy),
    # read from config/families/llm.yml, never a copy of it
    import yaml
    from pathlib import Path
    import neurobrix
    llm = yaml.safe_load((Path(neurobrix.__file__).parent / "config" / "families" / "llm.yml").read_text())
    monkeypatch.setattr(config, "get_family_config",
                        lambda family: {"modes": {"supported": ["agent"]}, "context": llm["context"]})
    return e


_CALLS = {
    "chat": lambda e, **kw: e.chat("hi", **kw),
    "complete": lambda e, **kw: e.complete([{"role": "user", "content": "hi"}], **kw),
}


@pytest.mark.parametrize("call", sorted(_CALLS))
@pytest.mark.parametrize("key", ["max_new_tokens", "temp", "steps"])
def test_an_unread_key_is_refused_by_chat_and_complete_before_any_decode(monkeypatch, call, key):
    e = _llm_engine(monkeypatch)
    with pytest.raises(ValueError) as refused:
        _CALLS[call](e, max_tokens=4, **{key: 1})
    msg = str(refused.value)
    assert msg.startswith(f"params key {key!r} is not read by this engine; it reads: ")
    assert "max_tokens" in msg and "temperature" in msg
    assert e._session.user_messages == [], "a refused chat request was added to the conversation"


@pytest.mark.parametrize("call", sorted(_CALLS))
def test_every_key_chat_and_complete_read_is_served(monkeypatch, call):
    e = _llm_engine(monkeypatch)
    monkeypatch.setattr("neurobrix.serving.engine.device_seed", lambda device, seed: None)
    with pytest.raises(_Reached) as reached:
        _CALLS[call](e, temperature=0.5, repetition_penalty=1.1, max_tokens=4, seed=7)
    inputs = reached.value.args[0]
    assert inputs["global.temperature"] == 0.5 and inputs["global.max_tokens"] == 4
    assert inputs["global.seed"] == 7 and inputs["global.input_token_ids"] == [1, 2, 3]
