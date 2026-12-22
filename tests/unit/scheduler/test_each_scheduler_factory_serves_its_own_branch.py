"""Each scheduler factory builds its own branch's steppers, and the Triton branch never reaches `neurobrix.pytorch`.

- In a process that runs the Triton branch, `SchedulerFactory` (which builds the PyTorch branch's stepper) refuses by
  name and names the Triton factory; in a process that runs the PyTorch branch, `TritonSchedulerFactory` refuses the
  same way.
- The Triton branch's executor copy builds its schedulers with the Triton factory alone, and its torch copies of the
  scheduler package and of the image leg are gone (the Triton branch runs `neurobrix.triton.scheduler` and
  `neurobrix.triton.flow.image_gen`).
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from neurobrix import branch_door
from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory
from neurobrix.triton.scheduler.factory import TritonSchedulerFactory
from tests.unit.scheduler.scheduler_configs import config

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"


@pytest.fixture
def branch():
    def choose(side):
        branch_door._CHOSEN[0] = side
    yield choose
    branch_door._CHOSEN[0] = None


def test_the_common_factory_refuses_in_a_triton_process(branch):
    branch("triton")
    with pytest.raises(RuntimeError, match="BRANCH REFUSED.*TritonSchedulerFactory"):
        SchedulerFactory.create(config("DDIMScheduler"), "toy")


def test_the_triton_factory_refuses_in_a_pytorch_process(branch):
    branch("pytorch")
    with pytest.raises(RuntimeError, match="BRANCH REFUSED.*SchedulerFactory"):
        TritonSchedulerFactory.create(config("DDIMScheduler"), "toy")


def test_the_triton_executor_copy_builds_with_the_triton_factory_alone():
    tree = ast.parse((SRC / "triton" / "core" / "runtime" / "executor.py").read_text(encoding="utf-8"))
    reached = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {"neurobrix.core.module.scheduler.factory", "neurobrix.pytorch.core.module.scheduler.factory"} & reached
    assert "neurobrix.triton.scheduler.factory" in reached


def test_the_triton_branch_holds_no_torch_copy_of_the_scheduler_package_or_the_image_leg():
    assert not (SRC / "triton" / "core" / "module" / "scheduler").exists()
    assert not (SRC / "triton" / "core" / "flow" / "image_gen.py").exists()
