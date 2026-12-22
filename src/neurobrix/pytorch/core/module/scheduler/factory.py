"""The PyTorch branch's diffusion scheduler, from the container's `modules/scheduler/scheduler_config.json`."""
from __future__ import annotations

from typing import Any, Mapping

from neurobrix.core.module.scheduler.solver import solver_of


class SchedulerFactory:

    @staticmethod
    def create(config: Mapping[str, Any], where: str):
        """The stepper of the solver `config` declares; `where` names the container's member in a refusal."""
        from neurobrix import branch_door
        if branch_door.chosen() == "triton":
            raise RuntimeError(
                "BRANCH REFUSED: SchedulerFactory builds the PyTorch branch's scheduler and this process runs the "
                "Triton branch; its scheduler comes from neurobrix.triton.scheduler.factory.TritonSchedulerFactory.")
        from neurobrix.pytorch.core.module.scheduler.stepper import SchedulerStepper
        return SchedulerStepper(solver_of(config, where))
