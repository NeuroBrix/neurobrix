"""A serving session's prefill chunk attends its own rows AND every cached key: the ONE reserve it has for that
(`price.session_chunk_attention_bytes`: rows x reach at the item size of its dense mask - the cache's dtype on the
compiled engine, float32 on the Triton engine) is priced into the decoder's activations
(`served_prefill.chunk_mask_bytes`, the keys and their dtype stated by pytorch/prism/served_prefill.py), and it is the
figure both engines' wrappers spend: a plain chunk on its mask, a chunk over spilled positions on its scores.

Before (2026-11-10): the walk priced the pass over its own rows only. Once the head's wrongly priced room was freed,
Qwen3-Coder-30B-A3B's served chunk rose to 4 096 rows on two V100-32GB and a 79 931-token turn ran its card out of
memory twice: the 15th chunk's 480 MiB mask (4 096 x 61 440 keys, fp16), then a spilled chunk's 3.2 GB of scores.

What this file does if the code is wrong:
1. the reserve is not rows x keys x the mask's item size per engine, or a non-positive extent is taken - red;
2. TinyLlama's served plan with the keys stated prices its decoder that reserve more than without them - exactly on the
   compiled engine (fp16; a V100's compiled attention writes no scores), and beside the scores its attention writes over
   the cached keys on the Triton engine (float32 mask; test_a_served_chunk_s_attention_is_priced_at_the_dearest_key_
   length_it_meets.py proves that figure) - red on a tree that prices nothing (difference 0);
3. the plan `solve_served` returns was not solved with the cached keys and their dtype stated - red;
4. a run's plan (no cached keys) moves - red.

No card. Run: python -m pytest tests/unit/prism/test_a_served_chunk_is_priced_with_the_cached_keys_it_attends.py
"""
import dataclasses

import pytest

from neurobrix.pytorch.prism.served_prefill import solve_served as SP_solve_served
from tests.unit.prism._pinned_machine import profile, V100_16GB, pin_dedicated_card

@pytest.fixture(autouse=True)
def _the_card_reads_as_the_profile_states(monkeypatch):
    """The plans read the card through `_prepare_devices`: pinned to the V100-16GB profile's own runtime facts
    (16151 MB, 306 MB of context), never the live card (card-less, the reading raised; on a card host it planned on
    whatever the card held at that moment)."""
    pin_dedicated_card(monkeypatch, 16151, 306, "an idle V100-16GB, as the profile states it")

from tests.unit.prism.test_the_generation_head_is_priced_at_its_one_row import _served


def test_the_reserve_is_rows_by_keys_at_the_engines_mask_item_size():
    from nbxtensor.dtype.itemsize import itemsize as triton_width
    from neurobrix.core.state.price import session_chunk_attention_bytes as reserve
    from neurobrix.pytorch.torch_dtypes import itemsize as width     # each branch hands in its own width reader
    assert reserve(4096, 61440, "float16", "compiled", width, masks=1) == 503316480 == 480 * 2 ** 20      # the 480 MiB of the failure
    assert reserve(4096, 61440, "float16", "triton", triton_width, masks=1) == 2 * 503316480                # its mask is float32
    assert reserve(128, 2048, "float32", "compiled", width, masks=1) == 128 * 2048 * 4
    assert reserve(128, 2048, "float16", "compiled", width, masks=2) == 2 * 128 * 2048 * 2     # one per read pattern
    for rows, keys, masks in ((0, 8, 1), (8, 0, 1), (8, 8, 0)):
        with pytest.raises(ValueError):
            reserve(rows, keys, "float16", "compiled", width, masks=masks)


SLIDING = {"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 64, "use_bidirectional_attention": None}


def test_the_read_patterns_are_counted_from_the_declared_layers():
    from neurobrix.core.runtime.kv_mask_facts import mask_patterns
    assert mask_patterns({"num_hidden_layers": 22}, "here") == 1                     # no key window declared: causal
    assert mask_patterns(SLIDING, "here") == 2
    assert mask_patterns({**SLIDING, "layer_types": ["sliding_attention"] * 5}, "here") == 1
    assert mask_patterns(None, "here") == 1          # an encoder-decoder describes no decoder: causal, one mask


@pytest.mark.parametrize("branch,mode,width", [("pytorch", "compiled", 2), ("triton", "triton", 4)])
def test_a_decoder_of_two_read_patterns_is_priced_two_masks(monkeypatch, branch, mode, width):
    """The layers of a decoder that alternates a window and the whole cache hold one mask each through a chunk."""
    import importlib
    solver_cls = importlib.import_module(f"neurobrix.{branch}.prism").PrismSolver
    prof = profile(V100_16GB, loader=importlib.import_module("neurobrix.triton.prism").loader) if branch == "triton" \
        else profile(V100_16GB)

    def decoder_bytes(facts):
        solver, c, cfg = _served(monkeypatch, mode)
        read = solver_cls._read_lm_config
        monkeypatch.setattr(solver, "_read_lm_config", lambda container: {**read(solver, container), **facts})
        cfg = dataclasses.replace(cfg, seq_len=512, prefill_keys=2048, prefill_key_dtype="float16")
        return solver.solve_smart(c, prof, cfg, serve_mode=True, mode=mode).component_memory["model"].activation_bytes
    assert decoder_bytes(SLIDING) - decoder_bytes({}) == 512 * 2048 * width


@pytest.mark.parametrize("branch,mode,width", [("pytorch", "compiled", 2), ("triton", "triton", 4)])
def test_a_served_encoder_decoder_is_priced_its_one_mask(branch, mode, width):
    """Whisper could not be served: its package holds no `lm_config`, and the price of its chunk read one."""
    import importlib
    from types import SimpleNamespace
    mem = SimpleNamespace(weight_bytes=1, activation_bytes=5, overhead_bytes=7, activation_profiled=True)
    asked = SimpleNamespace(seq_len=8, prefill_keys=448, prefill_key_dtype="float16")
    importlib.import_module(f"neurobrix.{branch}.prism.served_prefill").price_chunk_mask(
        {"model.decoder": mem}, ("model.decoder", {}), asked, mode, lambda *_a: 9, lambda: None)
    assert (mem.activation_bytes, mem.overhead_bytes) == (5 + 8 * 448 * width, 9)


@pytest.mark.parametrize("mode,itemsize", [("compiled", 2), ("triton", 4)])
def test_the_decoder_is_priced_the_mask_more_when_the_keys_are_stated(monkeypatch, mode, itemsize):
    solver, c, cfg = _served(monkeypatch, mode)
    if mode == "triton":
        from neurobrix.triton.prism import loader as triton_loader
        prof = profile(V100_16GB, loader=triton_loader)
    else:
        prof = profile(V100_16GB)
    at = dataclasses.replace(cfg, seq_len=512)
    without = solver.solve_smart(c, prof, at, serve_mode=True, mode=mode)
    with_keys = solver.solve_smart(c, prof,
                                   dataclasses.replace(at, prefill_keys=2048, prefill_key_dtype="float16"), serve_mode=True,
                                   mode=mode)
    more = with_keys.component_memory["model"].activation_bytes - without.component_memory["model"].activation_bytes
    if mode == "compiled":
        assert more == 512 * 2048 * itemsize, (more, 512 * 2048 * itemsize)
    else:
        assert more > 512 * 2048 * itemsize, (more, 512 * 2048 * itemsize)
    assert with_keys.component_memory["lm_head"].activation_bytes == without.component_memory["lm_head"].activation_bytes


def test_the_served_plan_is_solved_with_the_keys_it_attends(monkeypatch):
    solver, c, cfg = _served(monkeypatch, "compiled")
    plan, used = SP_solve_served(c, profile(V100_16GB), cfg, mode="compiled")
    kv = plan.kv_cache_plan
    assert used.prefill_keys == kv.max_cache_len == 2048 and used.seq_len == kv.prefill_chunk
    assert used.prefill_key_dtype == str(kv.dtype)


def test_a_run_states_no_cached_keys_and_its_plan_is_untouched(monkeypatch):
    solver, c, cfg = _served(monkeypatch, "compiled")
    at = dataclasses.replace(cfg, seq_len=512)
    assert at.prefill_keys is None
    a = solver.solve_smart(c, profile(V100_16GB), at, serve_mode=False, mode="compiled")
    solver2, c2, _ = _served(monkeypatch, "compiled")
    seen = []
    monkeypatch.setattr("neurobrix.core.state.price.session_chunk_attention_bytes", lambda *a_: seen.append(a_) or 0)
    b = solver2.solve_smart(c2, profile(V100_16GB), at, serve_mode=False, mode="compiled")
    assert not seen and a.component_memory["model"].activation_bytes == b.component_memory["model"].activation_bytes


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_a_pass_with_no_cached_keys_asks_nothing_of_the_mask(branch):
    import importlib
    from types import SimpleNamespace

    def asked(*_a):
        raise AssertionError("a pass over its own rows holds no chunk mask")
    mem = SimpleNamespace(weight_bytes=1, activation_bytes=5, overhead_bytes=7, activation_profiled=True)
    for held, declared in (({"lm": mem}, ("lm", {})), ({"lm": mem}, None), ({}, ("lm", {}))):
        importlib.import_module(f"neurobrix.{branch}.prism.served_prefill").price_chunk_mask(
            held, declared, SimpleNamespace(seq_len=512, prefill_keys=None), "compiled", asked, asked)
    assert (mem.activation_bytes, mem.overhead_bytes) == (5, 7)
