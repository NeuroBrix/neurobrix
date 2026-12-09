"""Compiled-mode paths must never import `triton` or `neurobrix.triton`.

Spawns a fresh child Python process with a sys.meta_path blocker that refuses
`triton`, `triton.*`, `neurobrix.triton`, and `neurobrix.triton.*`, then exercises
imports and realistic compiled-mode execution across Image DiT (Sana-style
height/width without seq_len), LLM (seq_len + PagedKVCache), and MoE
(expert_files.held_dtype + compiled execution).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_SRC = str(_REPO / "src")

_CHILD_SCRIPT = r"""
import copy
import importlib
import importlib.abc
import sys


_blocked_neurobrix_triton = []


class _RefuseTritonFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "neurobrix.triton" or fullname.startswith("neurobrix.triton."):
            _blocked_neurobrix_triton.append(fullname)
            raise ModuleNotFoundError(
                f"ZERO TRITON IN COMPILED MODE: blocked import of {fullname!r}"
            )
        if fullname == "triton" or fullname.startswith("triton."):
            raise ModuleNotFoundError(
                f"ZERO TRITON IN COMPILED MODE: blocked import of {fullname!r}"
            )
        return None


for k in list(sys.modules):
    if (
        k == "triton"
        or k.startswith("triton.")
        or k == "neurobrix.triton"
        or k.startswith("neurobrix.triton.")
    ):
        del sys.modules[k]

sys.meta_path.insert(0, _RefuseTritonFinder())

import torch

# 1. Import all shared / compiled-branch modules
for mod_name in (
    "neurobrix.pytorch.prism.runtime_widths",
    "neurobrix.pytorch.prism.structure",
    "neurobrix.pytorch.prism.flow_bindings",
    "neurobrix.pytorch.prism.solver",
    "neurobrix.core.optim.passes.normalize",
    "neurobrix.cli.engine_choice",
    "neurobrix.serving.engine",
    "neurobrix.core.runtime.executor",
    "neurobrix.core.runtime.graph_executor",
    "neurobrix.core.runtime.graph.promotion",
    "neurobrix.core.runtime.symbols",
):
    importlib.import_module(mod_name)

from neurobrix.pytorch.core.optim.passes import normalize
from neurobrix.core.runtime import expert_files
from neurobrix.pytorch.core.runtime.graph.compiled_sequence import CompiledSequence
from neurobrix.pytorch.core.runtime.graph.paged_kv_cache import PagedKVCache
from neurobrix.core.runtime.graph.promotion import _spatial_promotion_pass, promote_seq_len_scalars
from neurobrix.core.runtime.graph_executor import GraphExecutor
from neurobrix.core.runtime.shape_resolver import SymbolicShapeResolver
from neurobrix.pytorch.prism import flow_bindings, runtime_widths, structure
from neurobrix import branch_door
branch_door.choose("compiled")      # this child runs the PyTorch branch: its vendor files are that side's

# 2. Image DiT (Sana-style height/width symbols, NO seq_len symbol)
s_b = {"type": "symbol", "id": "s0", "trace": 1}
s_h = {"type": "symbol", "id": "s1", "trace": 4}
s_w = {"type": "symbol", "id": "s2", "trace": 4}
s_hw = {"type": "mul", "left": s_h, "right": s_w, "trace": 16}

dit_dag = {
    "torch_dtype": "bfloat16",
    "symbolic_context": {
        "symbols": {
            "s0": {"name": "batch", "trace_value": 1, "source": "input::x::dim_0"},
            "s1": {"name": "height", "trace_value": 4, "source": "input::x::dim_2"},
            "s2": {"name": "width", "trace_value": 4, "source": "input::x::dim_3"},
        }
    },
    "tensors": {
        "input::x": {
            "shape": [1, 2, 4, 4],
            "dtype": "float32",
            "input_name": "x",
            "symbolic_shape": {"dims": [s_b, 2, s_h, s_w], "concrete": [1, 2, 4, 4]},
        },
        "v_out": {
            "shape": [1, 2, 16],
            "dtype": "float32",
            "symbolic_shape": {"dims": [s_b, 2, s_hw], "concrete": [1, 2, 16]},
        },
        "y_out": {
            "shape": [1, 2, 16],
            "dtype": "float32",
            "symbolic_shape": {"dims": [s_b, 2, s_hw], "concrete": [1, 2, 16]},
        },
    },
    "ops": {
        "aten.view::0": {
            "op_type": "aten::view",
            "input_tensor_ids": ["input::x"],
            "output_tensor_ids": ["v_out"],
            "input_shapes": [[1, 2, 4, 4]],
            "output_shapes": [[1, 2, 16]],
            "attributes": {
                "args": [
                    {"type": "tensor", "tensor_id": "input::x"},
                    {"type": "list", "value": [1, 2, 16]},
                ],
                "shape": [1, 2, 16],
            },
        },
        "aten.add::0": {
            "op_type": "aten::add",
            "input_tensor_ids": ["v_out"],
            "output_tensor_ids": ["y_out"],
            "input_shapes": [[1, 2, 16]],
            "output_shapes": [[1, 2, 16]],
            "attributes": {
                "args": [
                    {"type": "tensor", "tensor_id": "v_out"},
                    {"type": "scalar", "value": 1.0},
                ],
            },
        },
    },
    "execution_order": ["aten.view::0", "aten.add::0"],
    "input_tensor_ids": ["input::x"],
    "output_tensor_ids": ["y_out"],
}

norm_dit = normalize.normalize_for_branch(dit_dag, "compiled")
assert norm_dit["execution_order"] == ["aten.view::0", "aten.add::0"]
norm_dit["execution_order"].append("mutated::0")
assert dit_dag["execution_order"] == ["aten.view::0", "aten.add::0"]

dit_seq = CompiledSequence(copy.deepcopy(dit_dag), torch.device("cpu"), torch.float32)
dit_seq.compile()
dit_x = torch.ones((1, 2, 6, 6), dtype=torch.float32)
dit_resolver = SymbolicShapeResolver(dit_seq.dag["symbolic_context"])
dit_resolver.bind_from_inputs({"x": dit_x}, dit_seq.dag["tensors"])
dit_seq.bind_weights({})
dit_seq.bind_inputs({"input::x": dit_x})
dit_seq.bind_symbols(dit_resolver)
dit_seq.run()
dit_outs = dit_seq.gather_outputs()
assert tuple(dit_outs["y_out"].shape) == (1, 2, 36), dit_outs["y_out"].shape
assert torch.allclose(dit_outs["y_out"], torch.full((1, 2, 36), 2.0))

# Exercise GraphExecutor sequential spatial promotion directly
seq_ge = GraphExecutor.__new__(GraphExecutor)
seq_ge.mode = "sequential"
seq_ge._dag = copy.deepcopy(dit_dag)
seq_ge._apply_sequential_spatial_promotion() if hasattr(seq_ge, "_apply_sequential_spatial_promotion") else _spatial_promotion_pass(
    seq_ge._dag,
    seq_ge._dag["tensors"],
    seq_ge._dag["ops"],
    seq_ge._dag["symbolic_context"]["symbols"],
    set(),
    set(),
)

# Exercise PrismProfile.attention_operands without triton
dev = structure.DeviceSpec(
    index=0,
    name="Test GPU",
    memory_mb=16384,
    compute_capability="8.0",
    supports_dtypes=["float32", "float16", "bfloat16"],
    architecture="ampere",
    brand=structure.DeviceBrand.NVIDIA,
)
prof = structure.PrismProfile(id="test-ampere", vendor="nvidia", devices=[dev])
assert prof.attention_operands in ("first", "widest", "narrowest", "float32", "compute"), prof.attention_operands

from neurobrix.cli import engine_choice
engine_choice.declare_for("compiled", prof)
try:
    engine_choice.declare_for("compiled", prof, proof_card=0)
except ValueError:
    pass
else:
    raise AssertionError("declare_for should refuse --proof-card in compiled mode")

# Exercise Prism runtime_widths & flow_bindings on the DiT DAG
bound_dit = flow_bindings.bind_from_shapes(dit_dag, {"x": (1, 2, 6, 6)})
assert bound_dit["s1"] == 6 and bound_dit["s2"] == 6, bound_dit
rw_dit = runtime_widths.runtime_dtypes(
    dit_dag,
    "bfloat16",
    "compiled",
    has_native_bf16=True,
    attention_operands=prof.attention_operands,
    contract=runtime_widths.conservative_contract("test"),
    stores_fp64=False,
)
assert rw_dit["y_out"] == "float32", rw_dit

# Exercise AMP_FP32_OPS path in runtime_widths (amp_fp32_output_dtype + built_output_dtype_name + graph_dtype_name)
rw_amp = runtime_widths.runtime_dtypes(
    {
        "torch_dtype": "bfloat16",
        "tensors": {
            "input::z": {"shape": [1, 4], "dtype": "bfloat16", "input_name": "z"},
            "r_out": {"shape": [1, 4], "dtype": "bfloat16"},
        },
        "ops": {
            "aten.rsqrt::0": {
                "op_type": "aten::rsqrt",
                "input_tensor_ids": ["input::z"],
                "output_tensor_ids": ["r_out"],
                "output_dtypes": ["torch.bfloat16"],
                "attributes": {"args": [{"type": "tensor", "tensor_id": "input::z"}]},
            },
        },
        "execution_order": ["aten.rsqrt::0"],
    },
    "bfloat16",
    "compiled",
    has_native_bf16=True,
    attention_operands=prof.attention_operands,
    contract=runtime_widths.conservative_contract("test"),
    stores_fp64=False,
)
assert rw_amp["r_out"] == "bfloat16", rw_amp

# 3. LLM (seq_len symbol + promote_seq_len_scalars + PagedKVCache path)
s_llm_b = {"type": "symbol", "id": "s0", "trace": 1}
s_seq = {"type": "symbol", "id": "s1", "trace": 5}
llm_dag = {
    "torch_dtype": "bfloat16",
    "symbolic_context": {
        "symbols": {
            "s0": {"name": "batch", "trace_value": 1, "source": "input::input_ids::dim_0"},
            "s1": {"name": "seq_len", "trace_value": 5, "source": "input::input_ids::dim_1"},
        }
    },
    "tensors": {
        "input::input_ids": {
            "shape": [1, 5],
            "dtype": "int64",
            "input_name": "input_ids",
            "symbolic_shape": {"dims": [s_llm_b, s_seq], "concrete": [1, 5]},
        },
        "mask": {
            "shape": [5, 5],
            "dtype": "float32",
            "symbolic_shape": {"dims": [s_seq, s_seq], "concrete": [5, 5]},
        },
        "sliced": {
            "shape": [5, 5],
            "dtype": "float32",
            "symbolic_shape": {"dims": [s_seq, s_seq], "concrete": [5, 5]},
        },
    },
    "ops": {
        "aten.ones::0": {
            "op_type": "aten::ones",
            "input_tensor_ids": [],
            "output_tensor_ids": ["mask"],
            "attributes": {
                "args": [{"type": "list", "value": [5, 5]}],
                "dtype": "torch.float32",
            },
        },
        "aten.slice::0": {
            "op_type": "aten::slice",
            "input_tensor_ids": ["mask"],
            "output_tensor_ids": ["sliced"],
            "attributes": {
                "args": [
                    {"type": "tensor", "tensor_id": "mask"},
                    {"type": "scalar", "value": 0},
                    {"type": "scalar", "value": 0},
                    {"type": "scalar", "value": 5},
                    {"type": "scalar", "value": 1},
                ],
            },
        },
    },
    "execution_order": ["aten.ones::0", "aten.slice::0"],
    "input_tensor_ids": ["input::input_ids"],
    "output_tensor_ids": ["sliced"],
}

promoted_llm = copy.deepcopy(llm_dag)
promote_seq_len_scalars(promoted_llm, promoted_llm["tensors"], promoted_llm["ops"])
ones_sz = promoted_llm["ops"]["aten.ones::0"]["attributes"]["args"][0]["value"]
assert all(isinstance(x, dict) and x.get("symbol_id") == "s1" for x in ones_sz), ones_sz

llm_seq = CompiledSequence(copy.deepcopy(llm_dag), torch.device("cpu"), torch.float32)
llm_seq.compile()
llm_ids = torch.zeros((1, 3), dtype=torch.int64)
llm_resolver = SymbolicShapeResolver(llm_seq.dag["symbolic_context"])
llm_resolver.bind_from_inputs({"input_ids": llm_ids}, llm_seq.dag["tensors"])
llm_seq.bind_weights({})
llm_seq.bind_inputs({"input::input_ids": llm_ids})
llm_seq.bind_symbols(llm_resolver)
llm_seq.run()
llm_outs = llm_seq.gather_outputs()
assert tuple(llm_outs["sliced"].shape) == (3, 3), llm_outs["sliced"].shape

from neurobrix.pytorch.core.runtime.graph.kv_cache_wrapper import KVCacheConfig

kv = PagedKVCache(
    KVCacheConfig(
        num_layers=1,
        num_kv_heads=2,
        k_head_dim=4,
        v_head_dim=4,
        max_cache_len=16,
        dtype="float32",
        initial_cache_len=0,
        page_tokens=4,
        async_release=False,
    ),
    page_tokens=4,
    async_release=False,
)
kv.update(
    0,
    torch.ones((1, 2, 3, 4), dtype=torch.float32),
    torch.full((1, 2, 3, 4), 2.0, dtype=torch.float32),
)
k_read, v_read = kv.get_cache(0)
assert tuple(k_read.shape) == (1, 2, 3, 4) and tuple(v_read.shape) == (1, 2, 3, 4)

# 4. MoE (expert_files.held_dtype with PyTorch DtypeReader + compiled execution)
from neurobrix.core.dtype.config import compiled_weight_dtype
from neurobrix.pytorch.torch_dtypes import itemsize as _pt_itemsize, parse_dtype as _pt_parse
_pt_reader = expert_files.DtypeReader(
    parse=_pt_parse,
    held=lambda s, c: _pt_parse(compiled_weight_dtype(s, c)),
    itemsize=_pt_itemsize,
)
held = expert_files.held_dtype("bfloat16", "float16", _pt_reader)
assert held == "float16", held

moe_dag = {
    "torch_dtype": "float32",
    "symbolic_context": {"symbols": {}},
    "tensors": {
        "input::h": {"shape": [2, 4], "dtype": "float32", "input_name": "h"},
        "param::w": {"shape": [4, 4], "dtype": "float32", "weight_name": "w"},
        "out": {"shape": [2, 4], "dtype": "float32"},
    },
    "ops": {
        "aten.mm::0": {
            "op_type": "aten::mm",
            "input_tensor_ids": ["input::h", "param::w"],
            "output_tensor_ids": ["out"],
            "attributes": {
                "args": [
                    {"type": "tensor", "tensor_id": "input::h"},
                    {"type": "tensor", "tensor_id": "param::w"},
                ],
            },
        },
    },
    "execution_order": ["aten.mm::0"],
    "input_tensor_ids": ["input::h"],
    "output_tensor_ids": ["out"],
}
moe_seq = CompiledSequence(moe_dag, torch.device("cpu"), torch.float32)
moe_seq.compile()
moe_seq.bind_weights({"param::w": torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32))})
moe_seq.bind_inputs({"input::h": torch.ones((2, 4), dtype=torch.float32)})
moe_seq.run()
moe_outs = moe_seq.gather_outputs()
assert torch.allclose(
    moe_outs["out"],
    torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
)

assert not _blocked_neurobrix_triton, f"blocked neurobrix.triton imports: {_blocked_neurobrix_triton}"
print("CHILD_OK")
"""


def test_compiled_never_imports_triton_across_families():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = _SRC
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"child exited {proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
    )
    assert "CHILD_OK" in proc.stdout
