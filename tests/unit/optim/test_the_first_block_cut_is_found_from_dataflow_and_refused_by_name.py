"""BlockCut reads a denoiser's repeated block stack from dataflow alone: where one large activation crosses
alone, and what repeats between those cuts. A graph with no stack, or whose tail leaks more than the stream, is
refused by name, never cut anyway."""
import pytest

from neurobrix.core.optim.block_cut import FirstBlockCutUnavailable, find_first_block_cut

STREAM = [2, 64, 32]


def _op(uid, op_type, ins, outs):
    return {"op_uid": uid, "op_type": op_type, "input_tensor_ids": ins, "output_tensor_ids": outs}


def _stack(blocks=6, leak=False, shape_change=False, with_pre_post=True):
    """patch-embed -> N x (norm, attention-ish, add, norm, mlp (4x wider), add) -> final norm -> proj. Conditioning
    `cond` (small) is produced first and read by every block."""
    tensors = {"cond": {"shape": [2, 1, 32], "dtype": "float32"}, "x0": {"shape": STREAM, "dtype": "float32"}}
    ops = {"c": _op("c", "aten::silu", ["input::t"], ["cond"]), "emb": _op("emb", "aten::convolution", ["input::img"], ["x0"])}
    order = ["c", "emb"]
    x = "x0"
    for k in range(blocks):
        def t(name, shape=STREAM):
            tensors[f"{name}{k}"] = {"shape": list(shape), "dtype": "float32"}
            return f"{name}{k}"
        steps = [("n", "aten::native_layer_norm", [x]), ("m", "aten::mul", ["@n", "cond"]),
                 ("q", "aten::addmm", ["@m"]), ("a", "aten::add", [x, "@q"]),
                 ("n2", "aten::native_layer_norm", ["@a"]), ("h", "aten::addmm", ["@n2"]),
                 ("g", "aten::gelu", ["@h"]), ("y", "aten::add", ["@a", "@g"])]
        made = {}
        for name, typ, ins in steps:
            shape = [2, 64, 128] if name in ("h", "g") else STREAM
            out = t(name, shape)
            made[name] = out
            ops[f"{name}{k}"] = _op(f"{name}{k}", typ, [made.get(i[1:], i) if i.startswith("@") else i for i in ins], [out])
            order.append(f"{name}{k}")
        x = made["y"]
    if with_pre_post:
        tensors["fin"] = {"shape": [2, 64, 8] if shape_change else STREAM, "dtype": "float32"}
        ops["fin"] = _op("fin", "aten::addmm", [x, "cond"], ["fin"])
        order.append("fin")
    if leak:                    # every unit also computes a small value that something after the stack reads
        sides = []
        for k in range(blocks):
            tensors[f"side{k}"] = {"shape": [2, 1, 4], "dtype": "float32"}
            ops[f"side{k}"] = _op(f"side{k}", "aten::sum", [f"y{k}"], [f"side{k}"])
            order.insert(order.index(f"y{k}") + 1, f"side{k}")
            sides.append(f"side{k}")
        tensors["u"] = {"shape": [2, 1, 4], "dtype": "float32"}
        ops["use"] = _op("use", "aten::add", sides, ["u"])
        order.append("use")
    return {"tensors": tensors, "ops": ops, "execution_order": order, "output_tensor_ids": ["fin"]}


def test_the_repeated_stack_is_cut_after_its_first_unit_and_at_its_last():
    g = _stack(6)
    cut = find_first_block_cut(g)
    order = g["execution_order"]
    assert cut.units >= 3
    assert order[cut.head_end].startswith("y") and order[cut.tail_end].startswith("y")
    assert cut.head_end < cut.tail_end
    assert g["tensors"][cut.head_tid]["shape"] == g["tensors"][cut.tail_tid]["shape"] == STREAM
    # the skipped ops are exactly those between the cuts that read the stream
    assert all(cut.head_end < i <= cut.tail_end for i in cut.skip)
    assert order.index("c") not in cut.skip


def test_a_graph_with_no_repeated_stack_is_refused_by_name():
    with pytest.raises(FirstBlockCutUnavailable, match="repeated block stack|too short"):
        find_first_block_cut(_stack(1))


def test_a_stream_that_changes_shape_across_the_tail_is_refused_by_name():
    g = _stack(6)
    g["tensors"]["y5"]["shape"] = [2, 32, 64]          # the same element count, another layout
    with pytest.raises(FirstBlockCutUnavailable, match="changes shape"):
        find_first_block_cut(g)


def test_a_tail_that_hands_more_than_the_stream_is_refused_by_name():
    g = _stack(6, leak=True)
    with pytest.raises(FirstBlockCutUnavailable, match="more than the stream"):
        find_first_block_cut(g)


def test_the_brick_imports_only_the_standard_library():
    import neurobrix.core.optim.block_cut as m
    src = open(m.__file__, encoding="utf-8").read()
    assert "torch" not in src and "nbxtensor" not in src and chr(0x2014) not in src
