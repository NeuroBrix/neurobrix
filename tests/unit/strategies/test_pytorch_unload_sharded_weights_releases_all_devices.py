"""Unit test for unload_sharded_weights releasing cache on every sharded device."""
from __future__ import annotations

from types import SimpleNamespace

from neurobrix.pytorch.strategies.shared_steps import unload_sharded_weights


def test_unload_sharded_weights_releases_every_device():
    synced, released = [], []
    unloaded = []
    exe = SimpleNamespace(_weights={"w": object()}, _is_fgp_mode=True, unload_weights=lambda: unloaded.append(True))
    strat = SimpleNamespace(
        context=SimpleNamespace(component_executors={"comp": exe}),
        get_component_devices=lambda c: ["cuda:0", "cuda:1"],
        _loaded_components={"comp"},
        synchronize_device=lambda d: synced.append(d),
        _release_device_cache=lambda d: released.append(d),
    )
    unload_sharded_weights(strat, "comp")
    assert unloaded == [True]
    assert exe._is_fgp_mode is False
    assert "comp" not in strat._loaded_components
    assert synced == ["cuda:0", "cuda:1"]
    assert released == ["cuda:0", "cuda:1"]


def test_unload_sharded_weights_handles_empty_devices():
    exe = SimpleNamespace(_weights={"w": object()}, unload_weights=lambda: None)
    strat = SimpleNamespace(
        context=SimpleNamespace(component_executors={"comp": exe}),
        get_component_devices=lambda c: [],
        _loaded_components={"comp"},
        synchronize_device=lambda d: None,
        _release_device_cache=lambda d: None,
    )
    unload_sharded_weights(strat, "comp")
    assert "comp" not in strat._loaded_components
