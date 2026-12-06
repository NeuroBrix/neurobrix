"""A reload probe that runs out of memory comes back as `ProbeOutOfMemory` — the device's bound now, which the measure
answers with a smaller component — never as a plain error that refuses the launch. Before: the reload child was not
wrapped, died on torch's "CUDA out of memory" (or nbxtensor's "GPU malloc failed") without saying anything, and the
parent raised a RuntimeError carrying the last 400 characters of its stderr, which had already lost the refusal's
first words; the busy re-plan was refused.

What each test would do if the code were wrong, in both Prism twins: a child dead on the allocator's refusal comes
back as a plain RuntimeError (red); the PyTorch twin does not know torch's refusal (red); any other failure is taken
for an out-of-memory (red); the reload child dies without saying its cause by name (red), each twin's child asked in
the mode that runs its reload (the PyTorch twin reloads under `compiled` only: asked `triton`, it answered its
unsupported-mode line and the test passed without reaching the reload)."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

TWINS = ("neurobrix.pytorch.prism.arena_probe", "neurobrix.triton.prism.arena_probe")
TORCH_OOM = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB. GPU 0 has a total capacity of "
             "15.77 GiB of which 3.88 MiB is free. Including non-PyTorch memory, this process has 3.59 GiB memory "
             + "in use. Of the allocated memory 3.45 GiB is allocated by PyTorch, " * 8)
NBX_OOM = "RuntimeError: GPU malloc failed: out of memory (requested 4294967296 bytes)\n" + "teardown noise\n" * 40


def _died(monkeypatch, A, stderr, stdout=""):
    monkeypatch.setattr(A.subprocess, "run", lambda *a, **k: NS(returncode=1, stdout=stdout, stderr=stderr))


@pytest.mark.parametrize("twin", TWINS)
def test_a_reload_child_dead_on_the_allocators_refusal_is_out_of_memory(twin, monkeypatch):
    A = importlib.import_module(twin)
    _died(monkeypatch, A, NBX_OOM)
    with pytest.raises(A.ProbeOutOfMemory):
        A.child("/nowhere/Sana", "text_encoder", "default-abc", "triton")


def test_the_pytorch_twin_knows_torchs_refusal_even_past_the_tail_it_says(monkeypatch):
    A = importlib.import_module(TWINS[0])
    _died(monkeypatch, A, TORCH_OOM)
    with pytest.raises(A.ProbeOutOfMemory, match="the arena probe of Sana:text_encoder xcompiled failed"):
        A.child("/nowhere/Sana", "text_encoder", "default-abc", "compiled")


def test_the_triton_twin_keeps_its_own_allocators_words(monkeypatch):
    """The Triton branch loads through nbxtensor only: torch's words are not its refusal (one branch, one allocator)."""
    A = importlib.import_module(TWINS[1])
    assert A._OOM_TEXTS == ("GPU malloc failed",)


@pytest.mark.parametrize("twin", TWINS)
def test_any_other_death_stays_a_failure(twin, monkeypatch):
    A = importlib.import_module(twin)
    _died(monkeypatch, A, "Traceback ...\nFileNotFoundError: components/text_encoder/graph.json")
    with pytest.raises(RuntimeError) as got:
        A.child("/nowhere/Sana", "text_encoder", "default-abc", "triton")
    assert not isinstance(got.value, A.ProbeOutOfMemory)


@pytest.mark.parametrize("twin", TWINS)
def test_a_said_out_of_memory_is_out_of_memory(twin, monkeypatch):
    A = importlib.import_module(twin)
    said = A.MARK + json.dumps({"error": "OutOfMemoryError: out of memory", "oom": True, "uncertified": False})
    _died(monkeypatch, A, "", stdout=said)
    with pytest.raises(A.ProbeOutOfMemory):
        A.child("/nowhere/Sana", "text_encoder", "default-abc", "triton")


@pytest.mark.parametrize("twin", TWINS)
def test_the_reload_child_says_its_cause_by_name(twin, tmp_path):
    """The real child, in reload mode, on a container that does not exist: it says its error in its MARK line."""
    A = importlib.import_module(twin)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    mode = "compiled" if twin == TWINS[0] else "triton"            # the mode each twin's child reloads under
    r = subprocess.run([sys.executable, "-m", twin, str(tmp_path / "nowhere"), "text_encoder", "default-abc",
                        mode], capture_output=True, text=True, env=env, timeout=300)
    line = next((l for l in r.stdout.splitlines() if l.startswith(A.MARK)), None)
    assert line is not None, (r.returncode, r.stderr[-1500:])
    got = json.loads(line[len(A.MARK):])
    assert got["error"] and got["oom"] is False and got["uncertified"] is False, got
    assert "nowhere" in got["error"], f"the child never reached its reload: {got['error']}"
