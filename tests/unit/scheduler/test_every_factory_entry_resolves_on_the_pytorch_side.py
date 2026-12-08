"""Every entry of the factories' string-named tables resolves to a class of the PyTorch branch.

The diffusion scheduler factory and the autoregressive factory name each module BY STRING in a table and import it on
first use; the compiled path is their only caller. An entry whose module is not where the lookup looks fails only when
a model uses it (a `--compiled` Sana run stopped with "Failed to import scheduler module ... dpm_solver_pp"). Here the
factory's own lookup is asked for every entry of its table, on a host with no GPU, and must return the class named,
from the PyTorch branch.
"""
import pytest

from neurobrix.pytorch.core.module.autoregressive.factory import AutoregressiveFactory
from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory

pytest.importorskip("torch")


def _resolves_on_the_pytorch_side(factory, key):
    module_path, class_name = factory._REGISTRY[key]
    cls = factory._get_class(module_path, class_name)
    assert isinstance(cls, type) and cls.__name__ == class_name, (key, cls)
    assert cls.__module__.startswith("neurobrix.pytorch."), (key, cls.__module__)


@pytest.mark.parametrize("key", sorted(SchedulerFactory._REGISTRY))
def test_every_scheduler_factory_entry_is_a_pytorch_class(key):
    _resolves_on_the_pytorch_side(SchedulerFactory, key)


@pytest.mark.parametrize("key", sorted(AutoregressiveFactory._REGISTRY))
def test_every_autoregressive_factory_entry_is_a_pytorch_class(key):
    _resolves_on_the_pytorch_side(AutoregressiveFactory, key)
