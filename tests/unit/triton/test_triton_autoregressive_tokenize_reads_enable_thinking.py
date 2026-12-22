"""TritonAutoregressiveHandler._tokenize hands the request's enable_thinking to a template that reads it, and refuses it
where the template does not."""
from types import SimpleNamespace

import pytest


def test_triton_autoregressive_tokenize_wires_enable_thinking(monkeypatch):
    # M9: drives REAL TritonAutoregressiveHandler._tokenize
    import neurobrix.triton.flow.autoregressive as ar_mod
    from neurobrix.triton.flow.autoregressive import TritonAutoregressiveHandler
    monkeypatch.setattr(ar_mod._nbx_device, "select", lambda idx: None)
    monkeypatch.setattr(ar_mod.Tensor, "from_numpy", staticmethod(lambda arr: SimpleNamespace(numpy=lambda: arr)))

    seen = {}

    class _FakeTok:
        def __init__(self, tpl):
            self._tpl = tpl
        def chat_template_text(self):
            return self._tpl
        def apply_chat_template(self, msgs, **kw):
            seen.update(kw)
            return [1, 2, 3]

    def _make_handler(tpl):
        h = object.__new__(TritonAutoregressiveHandler)
        vals = {"global.prompt": "hi", "global.chat_mode": True, "global.enable_thinking": True}
        h.ctx = SimpleNamespace(
            variable_resolver=SimpleNamespace(resolved=vals, get=lambda k, default=None: vals.get(k, default)),
            pkg=SimpleNamespace(defaults={}),
            modules={"tokenizer": _FakeTok(tpl)},
        )
        return h

    # Non-thinking template -> refused
    with pytest.raises(RuntimeError, match="enable_thinking"):
        _make_handler("{{ messages[0].content }}")._tokenize({"type": "autoregressive_text"}, None)
    # Thinking template -> passes enable_thinking=True
    toks = _make_handler("{% if enable_thinking %}<think>{% endif %}{{ messages[0].content }}")._tokenize({"type": "autoregressive_text"}, None)
    assert list(toks.numpy().reshape(-1)) == [1, 2, 3]
    assert seen.get("enable_thinking") is True
