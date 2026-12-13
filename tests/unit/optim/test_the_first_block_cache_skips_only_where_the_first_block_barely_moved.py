"""FirstBlockCache decides from the first block's output alone, opt-in, with a threshold and a skip budget that are
data. Tensors are plain floats here: the callbacks are the branch's, the decision is the brick's."""
from types import SimpleNamespace

import pytest

from neurobrix.core.flow.first_block_cache import FirstBlockCache

L1 = lambda a, b: abs(a - b) / abs(b)          # noqa: E731
SUB, ADD = (lambda a, b: a - b), (lambda a, b: a + b)


def _ctx(defaults=None, **resolved):
    return SimpleNamespace(pkg=SimpleNamespace(defaults=defaults or {}),
                           variable_resolver=SimpleNamespace(resolved=resolved))


def _run(heads, tails, threshold=0.05, max_skips=2):
    c = FirstBlockCache(threshold, max_skips, len(heads))
    out = []
    for i, (h, t) in enumerate(zip(heads, tails)):
        c.begin_step(i)
        if c.decide(h, L1):
            out.append(("skip", c.stand_in(h, ADD)))
        else:
            out.append(("run", t))
            c.record(h, t, SUB)
    return c, out


def test_a_step_whose_first_block_barely_moved_reuses_the_tail_residual():
    c, out = _run([10.0, 10.1, 10.2, 12.0, 12.1], [20.0, 20.4, 20.8, 25.0, 25.2])
    assert [k for k, _ in out] == ["run", "skip", "skip", "run", "run"]        # step 1, 2 skip; 3 moved; 4 is the last
    assert out[1][1] == pytest.approx(10.1 + (20.0 - 10.0))
    assert c.skipped == 2 and c.executed == 3


def test_never_the_first_or_the_last_step_and_never_beyond_the_budget():
    c, out = _run([10.0] * 7, [20.0] * 7, max_skips=2)
    assert [k for k, _ in out] == ["run", "skip", "skip", "run", "skip", "skip", "run"]


def test_a_step_that_moved_runs_in_full():
    c, out = _run([10.0, 13.0, 16.0, 19.0], [20.0, 26.0, 32.0, 38.0])
    assert [k for k, _ in out] == ["run"] * 4 and c.skipped == 0


def test_the_cache_is_off_unless_a_channel_asks_and_a_partial_ask_is_refused():
    assert FirstBlockCache.setup(_ctx(), 10) is None
    cache = FirstBlockCache.setup(_ctx(defaults={"first_block_cache": {"threshold": 0.1, "max_skips": 3}}), 10)
    assert (cache.threshold, cache.max_skips, cache.total) == (0.1, 3, 10)
    cache = FirstBlockCache.setup(_ctx(**{"global.first_block_threshold": 0.0, "global.first_block_max_skips": 1}), 8)
    assert (cache.threshold, cache.max_skips) == (0.0, 1)                         # a zero is an override, not absent
    with pytest.raises(RuntimeError, match="ZERO FALLBACK.*BOTH"):
        FirstBlockCache.setup(_ctx(**{"global.first_block_threshold": 0.1}), 8)


def test_the_brick_imports_no_tensor_library():
    import neurobrix.core.flow.first_block_cache as m
    src = open(m.__file__, encoding="utf-8").read()
    assert "torch" not in src and "nbxtensor" not in src and chr(0x2014) not in src
