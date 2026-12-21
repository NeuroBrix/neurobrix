"""A model imported with --drop-original-weights by an engine before the config/ and .cache/ layout keeps its only
weights in the NBXQ1 cache at <home>/cache/quant/<branch>/<fingerprint>, named by its component's .shards_dropped.json.
After the new engine starts (the configuration's door has run), each branch's resolver finds that cache where the
marker's fingerprint names it: the cache is not a work file and did not move.

Card-less: the resolution `_load_dropped_cache` does first (each branch twin's `_quant_cache_root() / fingerprint`
read by its `_read_cached_index`), and the purge's inspection, on a model laid out as main's drop leaves it.

What this test would do if the code were wrong: with the root under .cache/<branch>/quant (head 4436395) the index is
not found and the inspection names no cached mode: red for both branches."""
from __future__ import annotations

import importlib
import json

import pytest

from neurobrix.core import paths
from neurobrix.core.state.quant_cache_layout import inspect_quant_disk_cache, read_dropped_marker

_RUNTIME = {"pytorch": "neurobrix.pytorch.core.runtime.runtime_quant",
            "triton": "neurobrix.triton.core.runtime.runtime_quant"}


@pytest.mark.parametrize("branch", sorted(_RUNTIME))
def test_the_new_engine_finds_the_only_weights_where_the_marker_names_them(branch, tmp_path):
    rq = importlib.import_module(_RUNTIME[branch])
    home = paths.engine_home()
    model = paths.cache_dir() / "DroppedModel"
    comp = model / "components" / "lm"
    comp.mkdir(parents=True)
    (comp / "weights_index.json").write_text(json.dumps({"w": "shard_0.safetensors"}), encoding="utf-8")
    fp = "DroppedModel_lm_int8_0123abcd"
    (comp / ".shards_dropped.json").write_text(json.dumps({"mode": "int8", "fingerprint": fp}), encoding="utf-8")
    cache = home / "cache" / "quant" / branch / fp                    # where main's drop left the NBXQ1 cache
    cache.mkdir(parents=True)
    gs = rq.default_group_size()
    (cache / "manifest.json").write_text(json.dumps({
        "format": "NBXQ1", "format_tag": rq._library_quant_format_tag(), "mode": "int8", "group_size": gs,
        "saved_bytes": 3, "nbx_path": str(model.resolve()), "component": "lm"}), encoding="utf-8")
    (cache / "weights_index.json").write_text(json.dumps({"w": "w.nbxq1"}), encoding="utf-8")
    (cache / "w.nbxq1").write_bytes(b"qqq")

    paths.read_config()                                                # the new engine starts: the door has run
    marker = read_dropped_marker(str(model), "lm")
    index, saved = rq._read_cached_index(rq._quant_cache_root() / marker["fingerprint"], "int8", gs)
    assert index == {"w": "w.nbxq1"} and saved == 3
    info = inspect_quant_disk_cache(str(model))
    assert info["dropped_components"] and info["cached_quant_modes"] == ["int8"]
