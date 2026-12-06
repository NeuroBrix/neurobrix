"""The reload probe of a first launch proves what the load meets (register 23/11 21:12): its child ran certified-only,
so in a fresh home a bf16 container's load (bf16_to_fp16_kernel, an element-wise variant no table holds yet) was
refused before the serve was ready (DeepSeek-Coder-V2-Lite, deepseek-moe-16b-chat on --triton). The reload child now
runs as the run does; only the arena measure keeps its certified-only bound, where only a key the directory lacks bounds
it (an unproven element-wise variant is proven at its first launch, certified-only too); a confirmation run stays one.

What it would do if the claim were wrong: the reload child's environment forces NBX_AUTOTUNE_CERTIFIED_ONLY (red, both
twins); the arena measure loses its bound (red); a --certified-only parent no longer passes its refusal on (red)."""
import importlib

import pytest

TWINS = ("neurobrix.pytorch.prism.arena_probe", "neurobrix.triton.prism.arena_probe")


def _spy(monkeypatch, module):
    seen = {}

    def run(cmd, capture_output, text, env):
        seen["env"] = env
        raise RuntimeError("stop after the environment is seen")
    monkeypatch.setattr(module.subprocess, "run", run)
    return seen


@pytest.mark.parametrize("twin", TWINS)
@pytest.mark.parametrize("engine", ["triton", "compiled"])
def test_the_reload_child_is_not_a_confirmation_run(twin, engine, monkeypatch):
    A = importlib.import_module(twin)
    monkeypatch.delenv("NBX_AUTOTUNE_CERTIFIED_ONLY", raising=False)
    seen = _spy(monkeypatch, A)
    with pytest.raises(RuntimeError, match="stop after"):
        A.child("/nowhere/c", "lm_head", "hw", engine)
    assert "NBX_AUTOTUNE_CERTIFIED_ONLY" not in seen["env"]


@pytest.mark.parametrize("twin", TWINS)
def test_the_arena_measure_keeps_its_certified_only_bound(twin, monkeypatch):
    A = importlib.import_module(twin)
    monkeypatch.delenv("NBX_AUTOTUNE_CERTIFIED_ONLY", raising=False)
    seen = _spy(monkeypatch, A)
    with pytest.raises(RuntimeError, match="stop after"):
        A.child("/nowhere/c", "model", "hw", 2)
    assert seen["env"]["NBX_AUTOTUNE_CERTIFIED_ONLY"] == "1"


@pytest.mark.parametrize("twin", TWINS)
def test_a_confirmation_parent_passes_its_refusal_on_to_the_reload_child(twin, monkeypatch):
    A = importlib.import_module(twin)
    monkeypatch.setenv("NBX_AUTOTUNE_CERTIFIED_ONLY", "1")
    seen = _spy(monkeypatch, A)
    with pytest.raises(RuntimeError, match="stop after"):
        A.child("/nowhere/c", "lm_head", "hw", "triton")
    assert seen["env"]["NBX_AUTOTUNE_CERTIFIED_ONLY"] == "1"


class TileUnproven(RuntimeError):
    """Named as the library names it (nbxtensor.ops.ew_proof.TileUnproven): the classification reads the type's name."""


class KeyNotCertified(RuntimeError):
    pass


@pytest.mark.parametrize("twin", ("neurobrix.triton.prism.arena_probe",))
def test_only_a_key_the_directory_lacks_bounds_the_arena_measure(twin):
    """A key the certified directory lacks bounds the certified-only arena measure (the store serves nothing for it).
    An element-wise variant no table holds is proven at its first launch even certified-only (the library since its
    PR 41), so a TileUnproven there is a failed proof, as the library words it, and stops like any other error."""
    A = importlib.import_module(twin)
    assert A.serves_nothing_certified(KeyNotCertified("addmm M_BUCKET=9216"))
    assert not A.serves_nothing_certified(TileUnproven("ZERO FALLBACK: element-wise variant bf16_to_fp16_kernel is "
                                                        "not proven: unguarded (kept; stamp 93281ee799e5cd85)"))
    assert not A.serves_nothing_certified(TileUnproven("ZERO FALLBACK: element-wise class c: no candidate passes"))
    assert not A.serves_nothing_certified(RuntimeError("CUDA error: an illegal memory access"))
