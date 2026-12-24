"""The text a request gives as `--system` stands in a turn of its own before the prompt, for a language model and for
one that reads images and sounds, on both branches, in a cold run, through the daemon and over HTTP; it counts in the
prompt's length. Where the creator's chat template has no place for it the option is ignored, with one line."""
import json
from types import SimpleNamespace

import pytest

from neurobrix.core.config.container_contract import ContractRefusal
from neurobrix.core.module.tokenizer.chat_template import request_turns, writes_a_system_text
from neurobrix.core.runtime import prompt_length
from neurobrix.core.runtime.request_options import settle
from tests.unit.flow.test_a_sense_is_read_at_places_of_the_prompt import SQUARE, Container
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import LLM, THINKS, _args, _container, _engine

TALKS = "{{ bos_token }}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
#: templates with no place for a system text: one refuses the turn, one writes a text of its own
DEAF = ["{% if messages[0].role == 'system' %}{{ raise_exception('no system role') }}{% endif %}{{ messages[0].content }}",
        "[system]I am Phi.{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}{% endif %}{% endfor %}"]
VLM = {"type": "vlm", "vlm": {"vision_component": "vision", "audio_component": None}}
TURNS = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]


class Tokenizer:
    """A tokenizer whose chat template gives an id a character of each message."""

    def __init__(self, template=TALKS):
        self.template, self.asked = template, []

    def has_chat_template(self):
        return self.template is not None

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kwargs):
        self.asked.append(messages)
        return [ord(c) for m in messages for c in m["content"]]

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]


def test_a_system_text_goes_before_the_user_s_turn():
    assert request_turns("hi", "be brief") == TURNS
    assert request_turns("hi", None) == request_turns("hi", "") == TURNS[1:]


def test_a_template_with_a_place_for_the_system_text_is_told_from_the_others(tmp_path):
    from tests.unit.tokenizer_facts import config
    member = tmp_path / "modules" / "tokenizer" / "tokenizer_config.json"
    member.parent.mkdir(parents=True)
    for template, writes in [(TALKS, True), (None, False), *((one, False) for one in DEAF)]:
        member.write_text(json.dumps(config(chat_template=template)))
        assert writes_a_system_text(tmp_path) is writes
    member.write_text(json.dumps({k: v for k, v in config().items() if k != "chat_template"}))
    with pytest.raises(ContractRefusal, match="chat_template"):
        writes_a_system_text(tmp_path)


def test_a_language_model_reads_it_where_its_prompt_goes_through_the_template(tmp_path):
    asked = {"prompt": "hi", "system": "be brief"}
    talks = _container(tmp_path / "a", "llm", LLM, defaults={"chat_mode": True}, template=TALKS)
    assert settle(talks, asked).unread == ()
    assert settle(talks, {**asked, "chat_mode": False}).unread == ("system",)
    assert settle(talks, {"turns": "t.json", "system": "be brief", "chat_mode": False}).unread == ()
    raw = _container(tmp_path / "b", "llm", LLM, defaults={"chat_mode": False}, template=TALKS)
    assert settle(raw, asked).unread == ("system",)
    assert settle(raw, {**asked, "chat_mode": True}).unread == ()
    deaf = _container(tmp_path / "c", "llm", LLM, defaults={"chat_mode": True}, template=DEAF[1])
    assert settle(deaf, asked).said == "--system is not read by some-llm in mode text: ignored"
    assert settle(deaf, {"turns": "t.json", "system": "be brief"}).unread == ("system",)


def test_a_model_that_sees_reads_it_unless_its_container_writes_the_prompt(tmp_path):
    asked = {"prompt": "hi", "system": "be brief"}
    sees = _container(tmp_path / "a", "vlm", VLM, defaults={"prompt_template": None}, template=TALKS)
    assert settle(sees, asked).unread == ()
    assert settle(sees, {**asked, "set": ["global.prompt_template=U {text}"]}).unread == ("system",)
    own = _container(tmp_path / "b", "vlm", VLM, defaults={"prompt_template": "U {text}"}, template=TALKS)
    assert settle(own, asked).unread == ("system",)
    places = _container(tmp_path / "e", "vlm", VLM, defaults={"prompt_template": "U {text}", "system_prompt": ""}, template=TALKS)
    assert settle(places, asked).unread == (), "a container that says where it stands before its own template"
    several = _container(tmp_path / "c", "multimodal", {**VLM, "image_gen": {}}, defaults={"prompt_template": None},
                         template=TALKS)
    assert settle(several, {**asked, "mode": "text"}).unread == ()
    assert settle(several, {**asked, "mode": "image"}).unread == ("system",)
    draws = _container(tmp_path / "f", "multimodal", {**VLM, "image_gen": {}}, defaults={"system_prompt": ""}, template=TALKS)
    assert settle(draws, {**asked, "mode": "image", "input_image": "a.png"}).unread == ("input_image",)
    for name, template, unread in (("d", TALKS, ()), ("g", DEAF[1], ("system",)), ("h", None, ("system",))):
        hears = _container(tmp_path / name, "audio_llm", {"type": "audio_llm"}, template=template)
        assert settle(hears, asked).unread == unread


def test_it_counts_in_the_prompt_s_length(tmp_path, monkeypatch):
    (tmp_path / "topology.json").write_text(json.dumps({"flow": {"generation": {"type": "autoregressive_text"}}}))
    monkeypatch.setattr(prompt_length, "container_tokenizer", lambda root: Tokenizer())
    defaults = {"chat_mode": True, "max_tokens": 4}
    assert prompt_length.run_prompt_tokens(tmp_path, "hi", defaults, None) == 2
    assert prompt_length.run_prompt_tokens(tmp_path, "hi", defaults, None, system="be brief") == 10


def test_a_prompt_goes_through_the_template_when_asked_to_and_when_there_is_one():
    ids, tokenizer = [ord("h"), ord("i")], Tokenizer()
    assert prompt_length.prompt_token_ids(tokenizer, "hi", {}, False, False) == ids and tokenizer.asked == []
    assert prompt_length.prompt_token_ids(tokenizer, "hi", {}, False, True) == ids and tokenizer.asked == [TURNS[1:]]
    bare = SimpleNamespace(encode=tokenizer.encode)
    assert prompt_length.prompt_token_ids(bare, "hi", {}, False, True) == ids, "a tokenizer that knows no template"


def _ids_of(branch, resolved, tokenizer, monkeypatch):
    """The ids the language flow of `branch` prefills."""
    resolver = SimpleNamespace(resolved=resolved, get=lambda key, default=None: resolved.get(key, default))
    ctx = SimpleNamespace(modules={"tokenizer": tokenizer}, variable_resolver=resolver,
                          pkg=SimpleNamespace(defaults={"chat_mode": True}, topology={}, cache_path="."))
    if branch == "triton":
        from neurobrix.triton.flow import autoregressive as flow
        monkeypatch.setattr(flow._nbx_device, "select", lambda device: None)
        monkeypatch.setattr(flow, "Tensor", SimpleNamespace(from_numpy=lambda ids: ids))
        engine = next(c for c in vars(flow).values() if isinstance(c, type) and "_tokenize" in vars(c))
        return engine._tokenize(SimpleNamespace(ctx=ctx), {}, 0)[0].tolist()
    pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow import autoregressive as flow
    engine = next(c for c in vars(flow).values() if isinstance(c, type) and "_tokenize" in vars(c))
    return engine._tokenize(SimpleNamespace(ctx=ctx), {}, "cpu")[0].tolist()


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_the_language_flow_prefills_it(branch, monkeypatch):
    tokenizer = Tokenizer()
    given = {"global.prompt": "hi", "global.system": "be brief"}
    assert _ids_of(branch, given, tokenizer, monkeypatch) == [ord(c) for c in "be briefhi"]
    assert tokenizer.asked == [TURNS]
    assert _ids_of(branch, {"global.prompt": "hi"}, Tokenizer(), monkeypatch) == [ord(c) for c in "hi"]
    for silent in ({"global.chat_mode": False}, {}):
        with pytest.raises(RuntimeError, match="--system"):
            _ids_of(branch, {**given, **silent}, Tokenizer(TALKS if silent else None), monkeypatch)


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_the_tokenization_brick_of_each_branch_reads_it(branch, monkeypatch):
    if branch == "pytorch":
        pytest.importorskip("torch")
    brick = __import__(f"neurobrix.{branch}.core.module.text.processor",
                       fromlist=["TextProcessor"]).TextProcessor
    monkeypatch.setattr(brick, "_place", lambda self, ids, device: ids)
    given = {"global.system": "be brief"}
    read = lambda chat: brick(tokenizer=Tokenizer(), defaults={"chat_mode": chat}, topology={}, variable_resolver=SimpleNamespace(  # noqa: E731
        get=lambda key, default=None: given.get(key, default))).tokenize("hi", "cpu")
    assert read(True) == [ord(c) for c in "be briefhi"]
    with pytest.raises(RuntimeError, match="--system"):
        read(False)


@pytest.mark.parametrize("branch", ["triton", "pytorch"])
def test_the_tokenization_brick_hands_the_template_the_thinking_the_request_asks(branch, monkeypatch):
    if branch == "pytorch":
        pytest.importorskip("torch")
    brick = __import__(f"neurobrix.{branch}.core.module.text.processor", fromlist=["TextProcessor"]).TextProcessor
    monkeypatch.setattr(brick, "_place", lambda self, ids, device: ids)

    class Thinks(Tokenizer):
        chat_template_text = lambda self: self.template                                    # noqa: E731

        def apply_chat_template(self, messages, **kwargs):
            return kwargs.get("enable_thinking")
    for asked, template, told in ((True, THINKS, True), (False, THINKS, False), (None, THINKS, None), (None, TALKS, None)):
        given = SimpleNamespace(get=lambda key, default=None, asked=asked: {"global.enable_thinking": asked}.get(key, default))
        assert brick(tokenizer=Thinks(template), defaults={"chat_mode": True}, topology={}, variable_resolver=given).tokenize("hi", "cpu") is told


def test_the_turn_of_a_model_that_sees_holds_it(tmp_path):
    glm = Container(tmp_path / "a", "glm", resolved={"global.system": "be brief"})
    assert glm.text(glm.turn()) == "[be brief]<user>say<bot>"
    assert glm.text(glm.turn(glm.seen("image", SQUARE))) == "[be brief]<user><i>[I][I][I][I]</i>say<bot>"
    own = Container(tmp_path / "b", "janus", resolved={"global.system": "be brief"})
    with pytest.raises(RuntimeError, match="--system"):
        own.turn()


def test_the_daemon_is_handed_it(tmp_path, monkeypatch):
    from neurobrix.cli.commands import run
    from neurobrix.serving.engine import _ReadKeys
    kwargs = {}
    run._attach_optional_warm_kwargs(_args(system="be brief"), kwargs)
    assert kwargs == {"system": "be brief"}
    engine = _engine(tmp_path, _container(tmp_path, "llm", LLM, defaults={"chat_mode": True}, template=TALKS))
    assert engine._request_inputs("hi", _ReadKeys(kwargs))[0] == {
        "global.mode": "text", "global.prompt": "hi", "global.system": "be brief"}


def _asked_over_http(monkeypatch, tmp_path, messages):
    from neurobrix.serving.openai_api import routes
    from neurobrix.serving.openai_api import media_params
    monkeypatch.setattr(routes, "_spool", lambda door, name: tmp_path)
    model = _container(tmp_path, "vlm", VLM, defaults={"prompt_template": None}, template=TALKS)
    monkeypatch.setattr(media_params, "served_package", lambda door: SimpleNamespace(
        cache_path=tmp_path, manifest={"model_name": model.name, "family": "vlm"}, topology=model.topology, defaults=model.defaults))
    served = SimpleNamespace(supported=("text", "chat"), strict=False, refusal=lambda mode: None, family="vlm",
                             mode_arg=lambda mode: {}, required=(), converses_in="chat",
                             package=SimpleNamespace(cache_path=tmp_path, topology=model.topology))
    seen = []
    door = SimpleNamespace(daemon=SimpleNamespace(_call_engine=lambda name, params: seen.append(params)))
    routes._prepare_non_agent_chat(door, served, "m", {"messages": messages}, {}, None, None, "", {})[2]()
    return seen[0]


@pytest.mark.parametrize("role", ["system", "developer"])
def test_a_system_message_may_stand_before_the_one_user_message(monkeypatch, tmp_path, role):
    from neurobrix.serving.openai_api import errors
    ask = lambda *messages: _asked_over_http(monkeypatch, tmp_path, list(messages))   # noqa: E731
    user = {"role": "user", "content": "hi"}
    assert ask({"role": role, "content": "be brief"}, user) == {"prompt": "hi", "system": "be brief"}
    assert ask(user) == {"prompt": "hi"}
    assert ask(user, user) == {"messages": [user, user]}, "a conversation goes whole"
    for refused in ([user, {"role": role, "content": "x"}], [{"role": role, "content": "x"}], [],
                    [{"role": role, "content": [{"type": "image_url"}]}, user]):
        with pytest.raises(errors.ApiError):
            ask(*refused)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_thinking_is_asked_through_the_chat_template_alone(branch, monkeypatch):
    import importlib
    module = importlib.import_module({"pytorch": "neurobrix.pytorch.core.module.text.processor",
                                      "triton": "neurobrix.triton.core.module.text.processor"}[branch])
    from neurobrix.core.module.tokenizer import chat_template
    seen = []
    monkeypatch.setattr(chat_template, "tokenizer_chat_template_text", lambda tok: "the template")

    class Read(Exception):
        """The template's text was asked about."""

    def asked(thinking, text, defaults=None):
        seen.append(text)
        raise Read
    monkeypatch.setattr(chat_template, "validate_thinking_toggle", asked)
    encode = next(cls for cls in vars(module).values() if isinstance(cls, type) and hasattr(cls, "tokenize_for_diffusion"))
    for template, chat in ((TALKS, True), (TALKS, False), (None, True)):
        made = encode.__new__(encode)
        made._tokenizer, made._defaults = Tokenizer(template), {}
        made._resolver = SimpleNamespace(get=lambda key, default=None, _c=chat: {"global.chat_mode": _c}.get(key, default))
        with pytest.raises(Read):
            made.tokenize("hi", "cpu")
    assert seen == ["the template", None, None]
