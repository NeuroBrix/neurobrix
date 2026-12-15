"""A request that quantizes its weights is planned at the width the run holds them in.

Seen on the rack (2026-12-15, serve on one V100 16 GB, `--quantize-weights int8`): Prism declined op-level tiling
because "the weights resident while model runs (14974 MB) do not fit the room (12773 MB)", planned zero3 /
lazy_sequential, and only afterwards RuntimeQuant cast 196 tensors and saved 6 217.7 MB: the model then held 7 268 MB
and its head 520 MB, 7 788 MB that fit the card whole. Prism priced the fp16 bytes; the request's quantization never
reached the plan (`InputConfig` had no field for it), so a 7B int8 was never planned single_gpu on 16 GB and its long
request timed out at 900 s behind a streamed decode.

The cells: the arithmetic of the held width (`core.state.price.quantized_weight_bytes`, both branches' one rule); each
twin's planner prices the weights its loader casts at that width and every other weight at its own; the request's
quantization reaches the plan's InputConfig on the run and the serve paths; and the container cell plans the rack's
Qwen2.5-Coder-7B int8 whole on the 16 GB profile on both engines.

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=src:. python -m pytest -q \\
     tests/unit/prism/test_a_quantized_request_is_priced_at_the_width_it_holds.py
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.core.state.price import QUANT_SCALE_BYTES, quantized_weight_bytes, requested_weight_quant

ROOT = Path(__file__).resolve().parents[3]
MB = 1024 * 1024


# ───────────────────────────── the held width ─────────────────────────────

def test_int8_holds_one_byte_an_element_and_one_scale_a_row():
    assert quantized_weight_bytes([152064, 3584], "int8", 64) == 152064 * 3584 + 152064 * QUANT_SCALE_BYTES
    # the rack's lm_head: 520 MB held (the run's `[Compiled] 'lm_head': holds 1 tensors, 520 MB`)
    assert round(quantized_weight_bytes([152064, 3584], "int8", 64) / MB) == 520


@pytest.mark.parametrize("mode", ["int4", "int4_hadamard"])
def test_int4_holds_half_a_byte_an_element_and_one_scale_a_group(mode):
    assert quantized_weight_bytes([4096, 512], mode, 64) == 4096 * 512 // 2 + 4096 * (512 // 64) * QUANT_SCALE_BYTES


def test_a_weight_the_cast_cannot_take_has_no_held_width():
    assert quantized_weight_bytes([4096, 100], "int4", 64) is None, "input columns that do not divide by the group"
    assert quantized_weight_bytes([4096], "int8", 64) is None, "not 2D"
    assert quantized_weight_bytes(["s0", 4096], "int8", 64) is None, "a symbolic dimension"
    assert quantized_weight_bytes(None, "int8", 64) is None
    with pytest.raises(ValueError, match="quantized mode"):
        quantized_weight_bytes([2, 2], "none", 64)


def test_the_request_names_none_or_its_mode():
    assert requested_weight_quant(None) is None
    assert requested_weight_quant("none") is None
    assert requested_weight_quant("INT8") == "int8"
    with pytest.raises(ValueError, match="2-bit"):
        requested_weight_quant("int2")


# ───────────────────────────── each twin's planner ─────────────────────────────

N, K = 1024, 512          # a linear weight, read by aten::t then aten::mm (what both loaders cast)
VOCAB = 2000              # an embedding table, read by aten::embedding (what neither casts)


def _component():
    tensors = {
        "param::proj.weight": {"is_parameter": True, "weight_name": "proj.weight", "shape": [N, K], "dtype": "float16"},
        "param::embed.weight": {"is_parameter": True, "weight_name": "embed.weight", "shape": [VOCAB, K],
                                "dtype": "float16"},
        "param::odd.weight": {"is_parameter": True, "weight_name": "odd.weight", "shape": [N, 100], "dtype": "float16"},
    }
    ops = {
        "e": {"op_type": "aten::embedding", "input_tensor_ids": ["param::embed.weight", "ids"],
              "output_tensor_ids": ["h"]},
        "t": {"op_type": "aten::t", "input_tensor_ids": ["param::proj.weight"], "output_tensor_ids": ["wt"]},
        "m": {"op_type": "aten::mm", "input_tensor_ids": ["h", "wt"], "output_tensor_ids": ["y"]},
        "t2": {"op_type": "aten::t", "input_tensor_ids": ["param::odd.weight"], "output_tensor_ids": ["ot"]},
        "m2": {"op_type": "aten::mm", "input_tensor_ids": ["z", "ot"], "output_tensor_ids": ["y2"]},
    }
    graph = {"tensors": tensors, "ops": ops, "execution_order": ["e", "t", "m", "t2", "m2"]}
    index = {"tensors": {t["weight_name"]: {"size_bytes": t["shape"][0] * t["shape"][1] * 2, "shape": t["shape"],
                                            "dtype": "float16"} for t in tensors.values()}}
    return SimpleNamespace(graph=graph, weights_index=index)


def _twin(branch):
    if branch == "triton":
        from neurobrix.triton.prism import solver
    else:
        from neurobrix.pytorch.prism import solver
    return solver


STORED = {"proj.weight": N * K * 2, "embed.weight": VOCAB * K * 2, "odd.weight": N * 100 * 2}


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_unquantized_request_prices_every_weight_at_its_own_width(branch):
    S = _twin(branch)
    comp = _component()
    assert S._weight_quant(comp, None) is None
    assert S._consumed_weight_bytes(comp, 1.0, None) == sum(STORED.values())


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_int8_request_prices_the_linear_weights_its_loader_casts_at_int8(branch):
    S = _twin(branch)
    comp = _component()
    q = S._weight_quant(comp, "int8")
    held = N * K + N * QUANT_SCALE_BYTES + N * 100 + N * QUANT_SCALE_BYTES
    assert S._consumed_weight_bytes(comp, 1.0, q) == STORED["embed.weight"] + held, \
        "the two GEMM weights at int8, the embedding table at its own width"
    # a dtype factor (stored bf16 run in fp32, say) scales the weights the cast does not take, never the held int8
    assert S._consumed_weight_bytes(comp, 2.0, q) == 2 * STORED["embed.weight"] + held


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_an_int4_request_keeps_a_weight_whose_columns_do_not_divide_by_the_group(branch):
    S = _twin(branch)
    comp = _component()
    q = S._weight_quant(comp, "int4")
    g = q[1]
    assert K % g == 0 and 100 % g, "the cell's shapes: proj divides by the group, odd does not"
    taken = S._consumed_weight_bytes(comp, 1.0, q) - STORED["embed.weight"] - STORED["odd.weight"]
    assert taken == N * K // 2 + N * (K // g) * QUANT_SCALE_BYTES


def test_the_triton_arena_lays_out_only_the_weights_the_cast_leaves_dense():
    """A quantized weight is held in its own buffers (NBXQ1), not in the component's arena."""
    S = _twin("triton")
    comp = _component()
    q = S._weight_quant(comp, "int8")
    assert set(S._quantized_held_bytes(S._consumed_weights(comp), q)) == {"proj.weight", "odd.weight"}
    dense = S._held_weight_sizes(comp, "float16", exclude=frozenset({"proj.weight", "odd.weight"}))
    assert dense == [VOCAB * K * 2], "the arena holds the embedding table alone"


# ───────────────────────────── the request reaches the plan ─────────────────────────────

def _inputconfig_keywords(path: Path) -> set:
    keys = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "InputConfig":
            keys |= {k.arg for k in node.keywords if k.arg}
    return keys


@pytest.mark.parametrize("branch", ["pytorch", "triton"])
def test_the_input_config_carries_the_request_s_weight_quantization(branch):
    if branch == "triton":
        from neurobrix.triton.prism.profiler import InputConfig
    else:
        from neurobrix.pytorch.prism.profiler import InputConfig
    assert InputConfig().quantize_weights is None
    assert InputConfig(quantize_weights="int8").quantize_weights == "int8"


@pytest.mark.parametrize("site", ["src/neurobrix/cli/commands/run.py", "src/neurobrix/serving/engine.py"])
def test_the_run_and_the_serve_plans_are_handed_the_request_s_quantization(site):
    assert "quantize_weights" in _inputconfig_keywords(ROOT / site), \
        f"{site} builds the plan's InputConfig without the request's --quantize-weights"


@pytest.mark.usefixtures("branch_side")
@pytest.mark.branch_side("pytorch")
@pytest.mark.parametrize("flag,expect", [([], None), (["--quantize-weights", "int8"], "int8")])
def test_a_run_request_s_input_config_reads_its_quantize_weights_flag(tmp_path, flag, expect):
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    args = create_parser().parse_args(["run", "--model", "m", "--prompt", "hi", "--compiled", *flag])
    cfg = request_input_config(args, {"family": "llm", "dtype": "float16"}, "llm", tmp_path)
    assert cfg.quantize_weights == expect


# ───────────────────────────── the rack's model, on the rack's card ─────────────────────────────

MODEL = "Qwen2.5-Coder-7B-Instruct"


def _plan(mode, monkeypatch):
    from neurobrix.nbx import NBXContainer
    from tests.unit.prism._pinned_machine import (V100_16GB, container_root, no_door, pin_dedicated_card, pin_host,
                                                  pin_no_calibration, profile)
    root = container_root(MODEL)
    if not (root / "topology.json").exists():
        pytest.skip(f"{MODEL} is not installed here")
    no_door(monkeypatch)
    pin_host(monkeypatch, 257530, 200000, "the rack's host, idle")
    pin_dedicated_card(monkeypatch, 16151, 306, "the rack's 16 GB card, the cell's own")
    pin_no_calibration(monkeypatch)
    if mode == "triton":
        from neurobrix.triton.prism import PrismSolver
        import neurobrix.triton.prism.loader as loader
    else:
        from neurobrix.pytorch.prism import PrismSolver
        import neurobrix.pytorch.prism.loader as loader
    from neurobrix.cli import create_parser
    from neurobrix.cli.commands.run import request_input_config
    c = NBXContainer.load(str(root))
    man = c.get_manifest() or {}
    flag = {"triton": "--triton", "compiled": "--compiled"}[mode]
    args = create_parser().parse_args(["run", "--model", MODEL, "--prompt", "hi", "--max-tokens", "96",
                                       "--quantize-weights", "int8", flag])
    cfg = request_input_config(args, man, man.get("family"), c.cache_path)
    return PrismSolver().solve_smart(c, profile(V100_16GB, loader), cfg, mode=mode)


@pytest.mark.parametrize("mode", [pytest.param("compiled", marks=pytest.mark.branch_side("pytorch")),
                                  pytest.param("triton", marks=pytest.mark.branch_side("triton"))])
@pytest.mark.usefixtures("branch_side")
def test_the_rack_s_7b_int8_is_planned_whole_on_a_16_gb_card(monkeypatch, mode):
    plan = _plan(mode, monkeypatch)
    weights_mb = sum(m.weight_mb for m in plan.component_memory.values())
    # the run holds 7 788 MB (model 7 268 + head 520); the plan adds the 56 rotary tables (448 MB) the compiled loader
    # does not hold, an over-estimate in the safe direction and the same with or without quantization. At fp16 the
    # plan priced 14 974 MB.
    assert weights_mb < 8300, f"[{mode}] the plan priced {weights_mb:.0f} MB of weights; the run holds 7 788 MB"
    assert plan.strategy in {"single_gpu", "single_gpu_lifecycle"}, f"[{mode}] planned {plan.strategy!r}"
