"""What the draw tests share: each branch's run stream read as numpy, and an executor that armed it."""
import importlib

import numpy as np
import pytest

BRANCHES = ["pytorch", "triton"]
MODES = {"pytorch": "compiled", "triton": "triton"}


ROUNDED = {"bfloat16": 2.0 ** -7, "float16": 2.0 ** -10}     # one unit of the last place


def assert_the_library_s_draw(got, want, dtype="float32", scale=1.0):
    """`got`, the Triton branch's draw held in `dtype`, is torch's `want` times `scale`. torch's CPU logarithm and cosine
    are its vector library's, which differs by processor: 16 fp32 epsilons apart at most on Apple silicon (2026-12-22),
    counted against the draw's own scale (a value near 0 has no such ULP). A rounded dtype may then fall one unit off,
    seldom."""
    near = 32 * np.finfo(np.float32).eps * abs(scale)
    np.testing.assert_allclose(got, want, rtol=ROUNDED.get(dtype, 0.0), atol=near)
    assert dtype not in ROUNDED or (got == want).mean() > 0.9


class Stream:
    """One branch's armed stream."""

    def __init__(self, branch):
        self.branch = branch
        self.module = importlib.import_module({"pytorch": "neurobrix.pytorch.run_stream",
                                               "triton": "nbxtensor.random.rng_stream"}[branch])

    def arm(self, seed):
        self.module.set_run_seed(seed)

    def active(self):
        return self.module.active()

    def numbers(self, shape):
        return np.asarray(self.module.next_normal(shape))


def disarm():
    for branch in BRANCHES:
        Stream(branch).arm(None)


@pytest.fixture
def unarmed():
    pytest.importorskip("torch")        # it disarms both branches' streams, and torch's is one of them
    disarm()
    yield
    disarm()


def resolver(branch, contract, defaults, container=None):
    from neurobrix.core.runtime.resolution.variable_resolver import VariableResolver
    return VariableResolver(contract, defaults, container, {}, {}, device="cpu", mode=MODES[branch])


def armed_executor(branch, inputs, defaults, contract=None, container=None):
    """An executor of `branch` whose request armed the stream, and that stream."""
    executor_class = importlib.import_module(f"neurobrix.{branch}.core.runtime.executor").RuntimeExecutor
    executor = executor_class.__new__(executor_class)
    executor.mode = MODES[branch]
    executor.variable_resolver = resolver(branch, contract or {}, defaults, container)
    executor._arm_random_stream(inputs, defaults)
    return executor, Stream(branch)
