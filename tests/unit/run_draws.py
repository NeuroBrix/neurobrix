"""What the draw tests share: each branch's run stream read as numpy, and an executor that armed it."""
import importlib

import numpy as np
import pytest

BRANCHES = ["pytorch", "triton"]
MODES = {"pytorch": "compiled", "triton": "triton"}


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
