"""Parity and isolation tests for pytorch/kv_session.py and core/state/kv_session.py."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nbxtensor.memory import kv_session as lib_kv
from neurobrix.pytorch import kv_session as pt_kv

REPO = Path(__file__).resolve().parents[3]


def test_pytorch_kv_session_matches_library():
    owner = object()
    other_owner = object()
    cache_a = SimpleNamespace(holder=None)
    cache_b = SimpleNamespace(holder=None)
    a = pt_kv.KVSession(64, "plan")
    b = lib_kv.KVSession(64, "plan")

    assert (a.ceiling, a.source) == (b.ceiling, b.source) == (64, "plan")
    assert a.last_turn is None and b.last_turn is None
    assert a.held(owner) is None and b.held(owner) is None
    assert a.cache is None and b.cache is None

    a.bind(owner, "h", cache_a)
    b.bind(owner, "h", cache_b)
    assert a.held(owner) == b.held(owner) == "h"
    assert a.held(other_owner) is None and b.held(other_owner) is None
    assert a.cache is cache_a and b.cache is cache_b

    a.record([1, 2, 3, 4], matched=0, prompt=4, prefilled=4, padded=0)
    b.record([1, 2, 3, 4], matched=0, prompt=4, prefilled=4, padded=0)
    assert a.last_turn == b.last_turn
    assert a.turns == b.turns
    assert a.match([1, 2, 3, 9]) == b.match([1, 2, 3, 9]) == 3
    assert a.match([1, 2, 3, 4]) == b.match([1, 2, 3, 4]) == 3
    assert a.match([9, 2, 3, 4]) == b.match([9, 2, 3, 4]) == 0

    a.bind(owner, "h2", SimpleNamespace(holder=None))
    b.bind(owner, "h2", SimpleNamespace(holder=None))
    assert a.token_ids == b.token_ids == []

    cache_a2 = SimpleNamespace(holder=None)
    cache_b2 = SimpleNamespace(holder=None)
    a.bind(owner, "h3", cache_a2)
    b.bind(owner, "h3", cache_b2)
    a.record([1, 2, 3], matched=0, prompt=3, prefilled=3, padded=0)
    b.record([1, 2, 3], matched=0, prompt=3, prefilled=3, padded=0)

    from neurobrix.core.runtime.steps import drain
    from neurobrix.core.state.kv_session import session_turn_steps
    @session_turn_steps
    def _ok(self, kv):
        return 42
        yield
    @session_turn_steps
    def _boom(self, kv):
        raise RuntimeError("boom")
        yield
    assert drain(_ok(SimpleNamespace(ctx=SimpleNamespace(kv_session=a)))) == lib_kv.forgetting_on_failure(b, lambda: 42) == 42
    assert a.token_ids == b.token_ids == [1, 2, 3]

    with pytest.raises(RuntimeError):
        drain(_boom(SimpleNamespace(ctx=SimpleNamespace(kv_session=a))))
    with pytest.raises(RuntimeError):
        lib_kv.forgetting_on_failure(b, lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert a.token_ids == b.token_ids == []
    assert cache_a2.holder is None and cache_b2.holder is None

    with pytest.raises(ValueError):
        pt_kv.KVSession(0, "bad")
    with pytest.raises(ValueError):
        lib_kv.KVSession(0, "bad")


def test_pytorch_held_ids_and_chunk_rows_match_library():
    assert pt_kv.held_ids([10, 11], [12, 13], 3) == lib_kv.held_ids([10, 11], [12, 13], 3) == [10, 11, 12]
    assert pt_kv.held_ids([10, 11], [], 2) == lib_kv.held_ids([10, 11], [], 2) == [10, 11]
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        pt_kv.held_ids([10, 11], [12], 4)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        lib_kv.held_ids([10, 11], [12], 4)

    for abs_pos in (True, False):
        assert pt_kv.chunk_rows([1, 2, 3, 4, 5], 1, 2, abs_pos) == lib_kv.chunk_rows([1, 2, 3, 4, 5], 1, 2, abs_pos)
        assert pt_kv.chunk_rows([1, 2, 3], 0, 4, abs_pos) == lib_kv.chunk_rows([1, 2, 3], 0, 4, abs_pos)
    with pytest.raises(ValueError):
        pt_kv.chunk_rows([1, 2], 0, 0, True)
    with pytest.raises(ValueError):
        lib_kv.chunk_rows([1, 2], 0, 0, True)


def test_serving_session_and_kv_session_compiled_run_without_nbxtensor():
    script = """
import importlib.abc
import sys

class _BlockNbxt(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "nbxtensor" or fullname.startswith("nbxtensor."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockNbxt())
import neurobrix
from neurobrix import branch_door
branch_door.choose("compiled")

from neurobrix.serving.session import ConversationSession
from neurobrix.core.runtime.steps import drain
from neurobrix.core.state.kv_session import session_turn_steps
from neurobrix.pytorch.kv_session import KVSession, KVSession as PtKVSession, held_ids, chunk_rows

tok = type("Tok", (), {"apply_chat_template": lambda self, msgs, **kw: [1, 2, 3]})()
sess = ConversationSession(tok, 32, "test", {"keep_recent_turns": 1, "reply_room_tokens": 4, "summary_tokens": 4, "ask": "s", "header": "h"})
assert sess.ceiling == 32 and isinstance(sess.kv, PtKVSession)
kv = KVSession(16, "direct")
assert isinstance(kv, PtKVSession)
def _ok_steps(self, s):
    return "ok"
    yield
assert drain(session_turn_steps(_ok_steps)(type("F", (), {"ctx": type("C", (), {"kv_session": kv})()})())) == "ok"
assert held_ids([1, 2], [3], 3) == [1, 2, 3]
assert chunk_rows([1, 2, 3], 0, 2, True) == [(0, 2, [1, 2], [0, 1]), (2, 1, [3, 3], [2, 2])]
newly = {k for k in sys.modules if (k == "nbxtensor" or k.startswith("nbxtensor.")) and k not in pre_nbxt}
assert not newly, f"unexpected nbxtensor imports: {newly}"
print("OK")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK" in proc.stdout
