"""Parity and isolation tests for pure-Python KVSession and serving.session."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nbxtensor.memory import kv_session as lib_kv
from neurobrix.core.state import kv_session as eng_kv

REPO = Path(__file__).resolve().parents[3]


def test_kv_session_behavior_matches_library():
    owner = object()
    cache = SimpleNamespace(holder=None)
    a = eng_kv.KVSession(64, "plan")
    b = lib_kv.KVSession(64, "plan")

    assert a.held(owner) is None and b.held(owner) is None
    a.bind(owner, "h", cache)
    assert a.held(owner) == "h" and a.cache is cache
    b.bind(owner, "h", SimpleNamespace(holder=None))
    assert b.held(owner) == "h"

    a.record([1, 2, 3, 4], matched=0, prompt=4, prefilled=4, padded=0)
    b.record([1, 2, 3, 4], matched=0, prompt=4, prefilled=4, padded=0)
    assert a.last_turn == b.last_turn
    assert a.match([1, 2, 3, 9]) == b.match([1, 2, 3, 9]) == 3
    assert a.match([1, 2, 3, 4]) == b.match([1, 2, 3, 4]) == 3

    with pytest.raises(RuntimeError):
        eng_kv.forgetting_on_failure(a, lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        lib_kv.forgetting_on_failure(b, lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert a.token_ids == b.token_ids == []
    assert cache.holder is None


def test_held_ids_and_chunk_rows_match_library():
    assert eng_kv.held_ids([10, 11], [12, 13], 3) == lib_kv.held_ids([10, 11], [12, 13], 3) == [10, 11, 12]
    for abs_pos in (True, False):
        assert eng_kv.chunk_rows([1, 2, 3, 4, 5], 1, 2, abs_pos) == lib_kv.chunk_rows([1, 2, 3, 4, 5], 1, 2, abs_pos)


def test_serving_session_and_kv_session_import_without_nbxtensor_or_torch():
    script = """
import importlib.abc
import sys

class _BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockTorch())
import neurobrix
pre_nbxt = {k for k in sys.modules if k == "nbxtensor" or k.startswith("nbxtensor.")}

class _BlockNbxt(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname == "nbxtensor" or fullname.startswith("nbxtensor.")) and fullname not in pre_nbxt:
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockNbxt())
from neurobrix.serving.session import ConversationSession
from neurobrix.core.state.kv_session import KVSession, forgetting_on_failure, held_ids, chunk_rows

tok = type("Tok", (), {"apply_chat_template": lambda self, msgs, **kw: [1, 2, 3]})()
sess = ConversationSession(tok, 32, "test", {"keep_recent_turns": 1, "reply_room_tokens": 4, "summary_tokens": 4, "ask": "s", "header": "h"})
assert sess.ceiling == 32 and isinstance(sess.kv, KVSession)
assert held_ids([1, 2], [3], 3) == [1, 2, 3]
assert chunk_rows([1, 2, 3], 0, 2, True) == [(0, 2, [1, 2], [0, 1]), (2, 1, [3, 3], [2, 2])]
print("OK")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK" in proc.stdout
