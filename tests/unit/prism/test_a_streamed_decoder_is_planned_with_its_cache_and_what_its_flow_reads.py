"""A decoder the plan streams is the one its flow names: its cache is sized as its own, its pieces are cut knowing its
attention reads that cache, and what the flow reads beside its graph - its declared table, its head - is reserved.

TinyLlama on a V100-16GB, its installed container, the table its flow reads declared here (contract 2.6). What a cell
does if the code is wrong: the cache's bytes on no component, a stretch of the graph sliced across an attention that
reads the cache, the table or the head's matrix held by the base in no budget. No card."""
from __future__ import annotations

import importlib
import json

import pytest

from neurobrix.nbx import NBXContainer
from neurobrix.nbx.weight_presence import is_block_key
from tests.unit.decoder_facts import table
from tests.unit.prism._pinned_machine import (V100_16GB, container_root, impose_rung, pin_dedicated_card, pin_host,
                                              pin_no_calibration, profile)

MODEL = "TinyLlama-1.1B-Chat-v1.0"
MODES = pytest.mark.parametrize("branch,mode", [("pytorch", "compiled"), ("triton", "triton")])


@pytest.fixture
def plan_at(monkeypatch):
    """`plan_at(branch, mode, rung)`: the solver that planned TinyLlama there, its plan, and the partitions it cut."""
    def plan(branch, mode, rung):
        prism = importlib.import_module(f"neurobrix.{branch}.prism")
        cutter = importlib.import_module(f"neurobrix.{branch}.prism.layer_partition").LayerPartitioner
        pin_host(monkeypatch, 257530, 200000, "the rack's host, idle")
        pin_dedicated_card(monkeypatch, 16151, 306, "an idle V100-16GB")
        pin_no_calibration(monkeypatch)
        impose_rung(monkeypatch, rung)
        monkeypatch.setenv("NBX_FORCE_STRATEGY", "layer_streaming")
        cuts, real = [], cutter.__init__

        def spied(self, graph, *args, **kwargs):
            cuts.append((len(graph["ops"]), kwargs.get("cached_keys", False)))
            real(self, graph, *args, **kwargs)
        monkeypatch.setattr(cutter, "__init__", spied)
        root = container_root(MODEL)
        topology = json.loads((root / "topology.json").read_text(encoding="utf-8"))
        topology["components"]["model"].update(token_embedding=table("model", "embed_tokens.weight"),
                                               per_layer_token_embedding=None)
        solver = prism.PrismSolver()
        monkeypatch.setattr(solver, "_flow_topology", lambda container: topology)
        loader = importlib.import_module(f"neurobrix.{branch}.prism.loader")
        got = solver.solve_smart(NBXContainer.load(str(root)), profile(V100_16GB, loader=loader),
                                 prism.InputConfig(batch_size=1), mode=mode)
        return solver, got, cuts
    return plan


def _held_outside_the_blocks(component):
    index = json.loads((container_root(MODEL) / "components" / component / "weights_index.json").read_text("utf-8"))
    return sum(int(entry["size_bytes"]) for name, entry in index["tensors"].items() if not is_block_key(name))


@MODES
def test_the_table_its_flow_reads_is_reserved_beside_the_pieces(plan_at, branch, mode):
    solver, plan, cuts = plan_at(branch, mode, 2048)
    assert plan.strategy == "layer_streaming" and "model" in plan.layer_stream_plan
    constants = importlib.import_module(f"neurobrix.{branch}.prism.solver")._graph_constant_bytes
    graph = json.loads((container_root(MODEL) / "components" / "model" / "graph.json").read_text("utf-8"))
    assert "input::inputs_embeds" not in graph["input_tensor_ids"], "the table is reserved because it is declared"
    baked = constants(graph, stores_fp64=mode == "compiled")
    assert solver._layer_stream_constant_bytes - baked == _held_outside_the_blocks("model") > 0
    assert {cached for _ops, cached in cuts} == {True}, "the decoder's attention reads the cache of a plain run too"


@MODES
def test_the_cache_is_the_decoder_s_and_a_decoder_that_fits_whole_is_the_one_streamed(plan_at, branch, mode):
    """Every component fits the rung, and the streamed rung is asked: the cache's owner is the one that streams."""
    solver, plan, _ = plan_at(branch, mode, 8000)
    assert plan.strategy == "layer_streaming" and list(plan.layer_stream_plan) == ["model"], plan.selection_reason
    assert solver._lm_component_name == "model"
    assert plan.component_memory["model"].kv_bytes > 0 and not plan.component_memory["lm_head"].kv_bytes
