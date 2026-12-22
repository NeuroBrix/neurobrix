"""Every entry of the autoregressive factory's string-named table resolves to a class of the PyTorch branch.

The factory names each module BY STRING in a table and imports it on first use; the compiled path is its only caller.
An entry whose module is not where the lookup looks fails only when a model uses it. Here the factory's own lookup is
asked for every entry of its table, on a host with no GPU, and must return the class named, from the PyTorch branch.
"""
import pytest

from neurobrix.pytorch.core.module.autoregressive.factory import AutoregressiveFactory

pytest.importorskip("torch")


def _resolves_on_the_pytorch_side(factory, key):
    module_path, class_name = factory._REGISTRY[key]
    cls = factory._get_class(module_path, class_name)
    assert isinstance(cls, type) and cls.__name__ == class_name, (key, cls)
    assert cls.__module__.startswith("neurobrix.pytorch."), (key, cls.__module__)


@pytest.mark.parametrize("key", sorted(AutoregressiveFactory._REGISTRY))
def test_every_autoregressive_factory_entry_is_a_pytorch_class(key):
    _resolves_on_the_pytorch_side(AutoregressiveFactory, key)
