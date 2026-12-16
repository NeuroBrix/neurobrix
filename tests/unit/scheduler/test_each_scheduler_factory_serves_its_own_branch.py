"""Each scheduler factory builds its own branch's schedulers, and the Triton branch never reaches `neurobrix.pytorch`.

- In a process that runs the Triton branch, the common `SchedulerFactory` (which builds the PyTorch branch's
  schedulers from `neurobrix.pytorch.core.module.scheduler`) refuses by name and names the Triton factory; in a
  process that runs the PyTorch branch, `TritonSchedulerFactory` refuses the same way.
- Every name the core factory maps is either built by the Triton factory or listed below as not ported, with its
  reason: a container that declares such a name is refused by name on the Triton branch, never sent elsewhere.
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
from neurobrix.triton.scheduler import factory as triton_factory

SRC = Path(__file__).resolve().parents[3] / "src" / "neurobrix"

# Core names the Triton branch does not build yet, each with the reason (a refusal by name on that branch).
# The rectified-flow names left this list when the Triton factory began building them with its flow-matching Euler
# scheduler (15f6accec), as the PyTorch factory maps them into its `flow.flow_euler` module.
NOT_PORTED = {
    "LCMScheduler": "no Triton port of the LCM scheduler",
    "lcm": "no Triton port of the LCM scheduler",
    "latent_consistency": "no Triton port of the LCM scheduler",
}


@pytest.fixture
def branch():
    def choose(side):
        branch_door._CHOSEN[0] = side
    yield choose
    branch_door._CHOSEN[0] = None


def test_the_common_factory_refuses_in_a_triton_process(branch):
    branch("triton")
    with pytest.raises(RuntimeError, match="BRANCH REFUSED.*TritonSchedulerFactory"):
        SchedulerFactory._get_class("diffusion.ddim", "DDIMScheduler")


def test_the_triton_factory_refuses_in_a_pytorch_process(branch):
    branch("pytorch")
    with pytest.raises(RuntimeError, match="BRANCH REFUSED.*SchedulerFactory"):
        triton_factory.TritonSchedulerFactory.create({"_class_name": "ddim"})


def test_every_core_name_is_built_by_the_triton_factory_or_refused_with_its_reason(branch):
    branch("triton")
    built = set(triton_factory._ALIASES) | set(triton_factory._FLOW_EULER)
    missing = sorted(set(SchedulerFactory._REGISTRY) - built - set(NOT_PORTED))
    assert missing == [], f"core scheduler names the Triton factory neither builds nor lists as not ported: {missing}"
    stale = sorted(set(NOT_PORTED) & built)
    assert stale == [], f"listed as not ported yet built by the Triton factory: {stale}"
    for name in sorted(set(NOT_PORTED) - set(triton_factory._ALIASES)):
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            triton_factory.TritonSchedulerFactory.create({"_class_name": name})


def test_no_factory_turns_ddpm_into_another_scheduler(branch):
    """A DDPM scheduler is built by neither branch until one is written: no container declares that class (the
    catalogue scan of 08/12), and a name-to-name mapping onto DDIM or DPM++ would be a hardcode."""
    for name in ("DDPMScheduler", "ddpm"):
        assert name not in SchedulerFactory._REGISTRY
        assert name not in triton_factory._ALIASES
        branch("triton")
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            triton_factory.TritonSchedulerFactory.create({"_class_name": name})
        branch(None)


def test_the_triton_executor_copy_builds_with_the_triton_factory_alone():
    tree = ast.parse((SRC / "triton" / "core" / "runtime" / "executor.py").read_text(encoding="utf-8"))
    reached = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {"neurobrix.core.module.scheduler.factory", "neurobrix.pytorch.core.module.scheduler.factory"} & reached
    assert "neurobrix.triton.scheduler.factory" in reached


def test_the_triton_branch_holds_no_torch_copy_of_the_scheduler_package_or_the_image_leg():
    assert not (SRC / "triton" / "core" / "module" / "scheduler").exists()
    assert not (SRC / "triton" / "core" / "flow" / "image_gen.py").exists()
