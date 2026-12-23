"""Twin-branch unit tests for 24 GB unified-memory Prism sequential stage residency and automatic disk streaming."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neurobrix.core.flow.base import resident_together
from neurobrix.nbx.weight_presence import is_block_key
from tests.unit.decoder_facts import decoding, table


def _write_safetensors(path: Path, tensors: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {}
    body = bytearray()
    for name, (sf_dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": sf_dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hb = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


def test_audio_llm_and_vlm_sequential_stage_phases():
    audio_topo = decoding("audio_llm", "language_model", head="lm_head", audio={"stages": [
        {"component": "audio_tower", "execution": "forward"},
        {"component": "audio_projector", "execution": "forward"},
        {"component": "language_model", "execution": "autoregressive"},
    ]})
    cold = resident_together(audio_topo, "compiled", served=False)
    assert cold is not None
    assert sorted(map(sorted, cold)) == sorted([
        ["audio_projector", "audio_tower"],          # every window of a recording runs both: they stay together
        ["language_model", "lm_head"],
    ])
    served = resident_together(audio_topo, "triton", served=True)
    assert served is not None
    assert sorted(map(sorted, served)) == sorted([
        ["audio_projector", "audio_tower", "lm_head"],
        ["language_model", "lm_head"],
    ])

    vlm_omni = decoding("vlm", "language_model", head="lm_head", vlm={
        "vision_component": "vision_tower",
        "stages": [
            {"component": "vision_tower", "execution": "forward"},
            {"component": "extra_connector", "execution": "forward"},
            {"component": "language_model", "execution": "autoregressive"},
        ],
    }, image_gen={"components": {"dit": "image_dit", "vae": "image_vae"}})
    vlm_cold = resident_together(vlm_omni, "compiled", served=False)
    assert vlm_cold is not None
    assert {"vision_tower"} in vlm_cold
    assert {"extra_connector"} in vlm_cold
    assert {"image_dit", "image_vae"} in vlm_cold
    assert {"language_model", "lm_head"} in vlm_cold


def test_auto_disk_stream_promotes_oversized_ple_and_token_embed_twin_branches(tmp_path: Path):
    from neurobrix.pytorch.prism.disk_stream_plan import resolve_flow_read_budget as pt_resolve
    from neurobrix.triton.prism.disk_stream_plan import resolve_flow_read_budget as tr_resolve

    mib = 1024 * 1024
    comp_dir = tmp_path / "components" / "model.language_model"
    shard = comp_dir / "weights" / "shard_000.safetensors"
    bf16_ple = np.full((8, 16), 0x3F80, dtype=np.uint16).tobytes()
    bf16_tok = np.full((8, 4), 0x3F80, dtype=np.uint16).tobytes()
    bf16_proj = np.full((16, 4), 0x3F80, dtype=np.uint16).tobytes()
    _write_safetensors(
        shard,
        {
            "ple_token_embed.weight": ("BF16", (8, 16), bf16_ple),
            "token_embed.weight": ("BF16", (8, 4), bf16_tok),
            "ple_model_proj.weight": ("BF16", (16, 4), bf16_proj),
        },
    )
    (comp_dir / "weights_index.json").write_text(
        json.dumps(
            {
                "tensors": {
                    "ple_token_embed.weight": {
                        "shard": "shard_000.safetensors",
                        "shape": [8, 16],
                        "size_bytes": 5376 * mib,
                        "semantic": {"block_type": "emb"},
                    },
                    "token_embed.weight": {
                        "shard": "shard_000.safetensors",
                        "shape": [8, 4],
                        "size_bytes": 1280 * mib,
                        "semantic": {"block_type": "emb", "module": "token"},
                    },
                    "ple_model_proj.weight": {
                        "shard": "shard_000.safetensors",
                        "shape": [16, 4],
                        "size_bytes": 52 * mib,
                        "semantic": {"block_type": "proj"},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    lm = "model.language_model"
    (tmp_path / "topology.json").write_text(json.dumps(decoding(
        "vlm", lm, rows=table(lm, "token_embed.weight"), layer_rows=table(lm, "ple_token_embed.weight"))))
    container = SimpleNamespace(cache_path=str(tmp_path))
    sizes_by_comp = {
        "model.language_model": {
            "ple_token_embed.weight": 5376 * mib,
            "token_embed.weight": 1280 * mib,
            "ple_model_proj.weight": 52 * mib,
            "block.0.attn.q.weight": 100 * mib,
        }
    }
    avail = 8000 * mib

    # Disabled auto_budget_mb preserves existing default behavior (no automatic promotion)
    pt_raw_flow, pt_raw_ds, _ = pt_resolve(
        ["model.language_model"], sizes_by_comp, is_block_key, avail, ssd_stream_budget_mb=0, auto_budget_mb=0, container=container
    )
    tr_raw_flow, tr_raw_ds, _ = tr_resolve(
        ["model.language_model"], sizes_by_comp, is_block_key, avail, ssd_stream_budget_mb=0, auto_budget_mb=0, container=container
    )
    assert pt_raw_ds == {} and tr_raw_ds == {}
    assert pt_raw_flow == tr_raw_flow == (5376 + 1280 + 52) * mib

    # Enabled auto_budget_mb promotes oversized ple_token_embed.weight while keeping ple_model_proj.weight pinned
    pt_flow, pt_ds, pt_seg = pt_resolve(
        ["model.language_model"], sizes_by_comp, is_block_key, avail, ssd_stream_budget_mb=0, auto_budget_mb=128, container=container
    )
    tr_flow, tr_ds, tr_seg = tr_resolve(
        ["model.language_model"], sizes_by_comp, is_block_key, avail, ssd_stream_budget_mb=0, auto_budget_mb=128, container=container
    )
    assert "ple_token_embed.weight" in pt_ds["model.language_model"]
    assert "ple_model_proj.weight" not in pt_ds["model.language_model"]
    assert "ple_token_embed.weight" in tr_ds["model.language_model"]
    assert "ple_model_proj.weight" not in tr_ds["model.language_model"]
    assert pt_flow < 2000 * mib and pt_seg > 6000 * mib
    assert tr_flow < 2000 * mib and tr_seg > 6000 * mib


def test_a_disk_stream_embed_ref_has_the_shape_of_its_table_twin_branches():
    from neurobrix.pytorch.strategies.disk_tensor_stream import DiskStreamEmbedRef as PTDiskStreamEmbedRef
    from neurobrix.triton.strategies.disk_tensor_stream import DiskStreamEmbedRef as TRDiskStreamEmbedRef

    tok_spec = {"kind": "embed", "weight_key": "token_embed.weight", "shape": [262144, 2560], "sf_dtype": "BF16"}
    ple_spec = {"kind": "embed", "weight_key": "ple_token_embed.weight", "shape": [262144, 10752], "sf_dtype": "BF16"}

    for ref_cls in (PTDiskStreamEmbedRef, TRDiskStreamEmbedRef):
        tok_ref = ref_cls(None, {"token_embed.weight": tok_spec}, device="cpu")
        ple_ref = ref_cls(None, {"ple_token_embed.weight": ple_spec}, device="cpu")
        assert tok_ref.shape == (262144, 2560)
        assert ple_ref.shape == (262144, 10752)


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_prompt_margin_holds_the_places_of_an_image_and_the_window_bounds_it(branch, tmp_path: Path):
    import importlib
    from neurobrix.core.config.container_contract import ContractRefusal
    from neurobrix.core.state.price import prompt_margin_of
    from tests.unit.vlm_container import front_end
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver").PrismSolver()
    answers = SimpleNamespace(cache_path=tmp_path, topology={"flow": {"vlm": {"image_variable": "global.image"}}})
    with pytest.raises(ContractRefusal, match="preprocessor_config.json"):
        prompt_margin_of(answers, {})
    front_end(tmp_path, "gemma", max_soft_tokens=1120)
    assert prompt_margin_of(answers, {"prompt_margin": 64}) == 64 + 1120
    text = SimpleNamespace(cache_path=tmp_path, topology={"flow": {}})
    assert prompt_margin_of(text, {"prompt_margin": 64}) == 64, "a model that reads no image"

    solver._serve_mode = True
    solver._read_defaults = lambda _c: {"max_tokens": 512, "prompt_margin": 64}
    solver._kv_declared = lambda _c: ("model.language_model", {"window": 1024})
    assert solver._kv_min_tokens(answers) == 1024


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_each_declared_table_is_found_among_the_streamed_ones_by_its_name(branch):
    """Both tables of a Gemma 4 decoder streamed from disk, beside the 0-d scale buffers its base executor holds: each
    is read by the weight the container names."""
    import importlib
    gather = importlib.import_module({"pytorch": "neurobrix.pytorch.core.flow.table_gather",
                                      "triton": "neurobrix.triton.flow.table_gather"}[branch])
    ref_cls = importlib.import_module(f"neurobrix.{branch}.strategies.disk_tensor_stream").DiskStreamEmbedRef
    from neurobrix.core.runtime.lm_facts import per_layer_token_table, token_table
    lm = "model.language_model"
    shapes = {"token_embed.weight": [262144, 2560], "ple_token_embed.weight": [262144, 10752]}
    topology = decoding("vlm", lm, rows=table(lm, "token_embed.weight"), layer_rows=table(lm, "ple_token_embed.weight"))

    class _FakeStrat:
        def make_disk_stream_embed_ref(self, specs, *, device, compute_dtype=None):
            return ref_cls(self, specs, device=device, compute_dtype=compute_dtype)

    scalar_buf = SimpleNamespace(ndim=0, shape=())
    executor = SimpleNamespace(
        _weights={"token_embed.embed_scale": scalar_buf, "ple_token_embed.embed_scale": scalar_buf},
        device="cpu", dtype=None, disk_stream_strategy=_FakeStrat(),
        disk_stream_specs={k: {"kind": "embed", "weight_key": k, "shape": s, "sf_dtype": "BF16"}
                           for k, s in shapes.items()})
    ctx = SimpleNamespace(executors={lm: executor})

    def loads(component):
        raise AssertionError(f"{component} is streamed: nothing to load")
    for facts, weight in ((token_table, "token_embed.weight"), (per_layer_token_table, "ple_token_embed.weight")):
        assert gather.TokenRows(ctx, loads, facts(topology, lm)).table().shape == tuple(shapes[weight])


def test_detect_and_fuse_moe_fuses_indexed_bmm_for_multimodal_family():
    from neurobrix.core.runtime.graph.moe_fusion import detect_and_fuse_moe
    from neurobrix.pytorch.neurotax import moe_tokens

    dag = {
        "tensors": {
            "param::block.0.expert.ffn_gate_up": {"shape": [8, 16, 32], "dtype": "bfloat16", "consumer_op_uids": ["aten.index::1"]},
            "idx": {"shape": [12], "dtype": "int64", "consumer_op_uids": ["aten.index::1"]},
            "w_sel": {"shape": [12, 16, 32], "dtype": "bfloat16", "consumer_op_uids": ["aten.bmm::1"]},
            "x": {"shape": [12, 32, 1], "dtype": "bfloat16", "consumer_op_uids": ["aten.bmm::1"]},
            "out": {"shape": [12, 16, 1], "dtype": "bfloat16", "consumer_op_uids": []},
        },
        "ops": {
            "aten.index::1": {
                "op_type": "aten::index",
                "input_tensor_ids": ["param::block.0.expert.ffn_gate_up", "idx"],
                "output_tensor_ids": ["w_sel"],
            },
            "aten.bmm::1": {
                "op_type": "aten::bmm",
                "input_tensor_ids": ["w_sel", "x"],
                "output_tensor_ids": ["out"],
            },
        },
        "execution_order": ["aten.index::1", "aten.bmm::1"],
    }
    detect_and_fuse_moe(dag, "multimodal", tokens=moe_tokens())
    assert "aten.index::1" not in dag["ops"]
    assert dag["ops"]["aten.bmm::1"]["op_type"] == "custom::indexed_bmm"
    assert dag["ops"]["aten.bmm::1"]["input_tensor_ids"] == ["param::block.0.expert.ffn_gate_up", "idx", "x"]
