"""The Triton branch's diffusion scheduler, from the container's `modules/scheduler/scheduler_config.json`."""
from __future__ import annotations

from typing import Any, Mapping

from neurobrix.core.module.scheduler.solver import solver_of


class TritonSchedulerFactory:

    @staticmethod
    def create(config: Mapping[str, Any], where: str):
        """The stepper of the solver `config` declares; `where` names the container's member in a refusal."""
        from neurobrix import branch_door
        if branch_door.chosen() == "pytorch":
            raise RuntimeError(
                "BRANCH REFUSED: TritonSchedulerFactory builds the Triton branch's scheduler and this process runs the "
                "PyTorch branch; its scheduler comes from "
                "neurobrix.pytorch.core.module.scheduler.factory.SchedulerFactory.")
        from neurobrix.triton.scheduler.stepper import TritonSchedulerStepper
        return TritonSchedulerStepper(solver_of(config, where))
