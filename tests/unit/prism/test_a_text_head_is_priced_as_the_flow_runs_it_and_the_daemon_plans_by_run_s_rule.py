"""Two prices nobody held (the Dell's reading, 2026-11-10 17:06, Qwen3-Coder-30B-A3B served on two V100-32GB: 3 562 MB
of "activations" for a head whose weight is 593 MB - more than one resident expert block):

1. the head's `aten::t` of its weight was priced as a weight-sized tensor on the compiled engine, kept "by measurement
   owed" for the dtype engine's fp32 copy - but the flow runs the TEXT generation head with AMP off, where nothing is
   copied: the view is free there as on the Triton engines (`FlowBindings.head_runs_without_amp`);
2. the daemon planned every served family at `batch_size=2`, `dtype="float16"`, literals from its first commit, so a
   served LLM's head was scaled x2 for a batch nobody sends. It plans by `run`'s rule (`request_batch`), and no dtype is
   a request's to state (`core/dtype/creator`).
What this would do if the code were wrong: card memory reserved for nothing, fewer resident expert blocks, or a served
upscaler planned for two images."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurobrix.pytorch.prism.flow_bindings import FlowBindings
from tests.unit.decoder_facts import decoding

ROOT = Path(__file__).resolve().parents[3]


def _bindings(tmp_path, gen):
    for name in ("language_model", "lm_head", "gen_head"):
        (tmp_path / "components" / name).mkdir(parents=True, exist_ok=True)
    return FlowBindings(decoding("autoregressive_generation", "language_model", head=gen["head_component"],
                                 generation=gen), tmp_path, "m")


def test_only_the_text_generation_head_runs_without_amp(tmp_path):
    fb = _bindings(tmp_path, {"type": "autoregressive_text", "lm_component": "language_model",
                              "head_component": "lm_head"})
    assert fb.head_runs_without_amp("lm_head") is True
    assert fb.head_runs_without_amp("language_model") is False
    # an image generation of a model that also answers in text: its image head keeps its AMP, its text head does not
    topology = decoding("autoregressive_generation", "language_model", head="gen_head", components=["lm_head"],
                        generation={"type": "autoregressive_image"}, vlm={"head_component": "lm_head"})
    image = FlowBindings(topology, tmp_path, "m")
    assert image.head_runs_without_amp("gen_head") is False
    assert image.head_runs_without_amp("lm_head") is True
    assert FlowBindings({"flow": {}}, tmp_path, "m").head_runs_without_amp("lm_head") is False


def test_the_flow_still_turns_the_text_head_s_amp_off_where_the_price_says_so():
    """The price reads a line of the head every flow runs (`LogitsHead`): if it stops turning AMP off, this fails before
    a plan is wrong."""
    torch = pytest.importorskip("torch")
    from neurobrix.pytorch.core.flow.logits_head import LogitsHead
    engine, at_run = SimpleNamespace(amp_enabled=True), []

    def run(inputs):
        at_run.append(engine.amp_enabled)
        return {"logits": inputs["h"]}
    head = SimpleNamespace(dag={"input_tensor_ids": ["input::h"]}, run=run, _dtype_engine=engine, dtype="float16")
    ctx = SimpleNamespace(executors={"lm_head": head}, compute_dtype=lambda component: torch.float16,
                          persistent_mode=False)
    LogitsHead(ctx, lambda component: None, "lm_head")(torch.zeros(1, 1, 4))
    assert at_run == [False]


@pytest.mark.parametrize("defaults", [{}, {"guidance_scale": 4.5}])   # a served LLM; a flow that guides no decode
def test_the_batch_of_a_plan_follows_the_request_not_a_literal(defaults):
    from neurobrix.pytorch.prism.request_config import request_batch
    assert request_batch(None, defaults, 1, {"flow": {"type": "autoregressive_text"}}, None) == (1, None)


def test_a_serving_session_gets_the_same_two_as_plan_fields():
    """The batch and the guidance passes, and no dtype: each component computes in its creator's."""
    from neurobrix.pytorch.prism.request_config import served_plan_fields
    assert served_plan_fields({}, {"flow": {"type": "autoregressive_text"}}, None) == {"batch_size": 1, "guidance_passes": None}


def test_the_compiled_engine_reads_the_text_head_s_transpose_in_place_and_no_other(tmp_path):
    from neurobrix.pytorch.prism.profiler import ActivationProfiler, InputConfig
    fb = _bindings(tmp_path, {"type": "autoregressive_text", "lm_component": "language_model",
                              "head_component": "lm_head"})
    cfg = InputConfig(batch_size=1, flow=fb)
    free = ActivationProfiler.weight_transposes_free
    assert free(cfg, "lm_head") and not free(cfg, "language_model")
    assert not free(InputConfig(batch_size=1), "lm_head")


def test_the_daemon_states_no_batch_and_no_dtype_of_its_own():
    tree = ast.parse((ROOT / "src/neurobrix/serving/engine.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "InputConfig":
            literal = {k.arg for k in node.keywords if k.arg in ("batch_size", "dtype")
                       and isinstance(k.value, ast.Constant)}
            assert not literal, f"the daemon's InputConfig states {sorted(literal)} as literals"


def _head_graph():
    """A linear head as the build writes it: aten::t of the weight, then aten::mm with the hidden rows."""
    t = lambda shape, **kw: {"shape": list(shape), "dtype": "float16", **kw}                     # noqa: E731
    op = lambda uid, kind, ins, outs: {"op_uid": uid, "op_type": kind, "input_tensor_ids": ins,   # noqa: E731
                                       "output_tensor_ids": outs,
                                       "attributes": {"args": [{"type": "tensor", "tensor_id": i} for i in ins]}}
    ops = [op("t::0", "aten::t", ["param::w"], ["wt"]), op("mm::0", "aten::mm", ["input::h", "wt"], ["logits"])]
    return {"tensors": {"input::h": t([1, 64], is_input=True), "param::w": t([1000, 64]), "wt": t([64, 1000]),
                        "logits": t([1, 1000])},
            "ops": {o["op_uid"]: o for o in ops}, "execution_order": [o["op_uid"] for o in ops],
            "input_tensor_ids": ["input::h"], "output_tensor_ids": ["logits"], "torch_dtype": "float16"}


def test_a_head_run_with_amp_off_copies_no_operand_to_fp32(tmp_path):
    """On fp16 hardware an uncontracted mm runs under the fp32 wrapper, which copies its weight to fp32 while it runs
    - priced, rightly, for a component with AMP on. The flow's text head has AMP off: no wrapper, no copy (Qwen3-Coder:
    1 187 MB planned for a copy no run makes, 2026-11-10)."""
    from neurobrix.pytorch.prism.runtime_widths import conservative_contract, plan_time_contract, runtime_widths
    fb = _bindings(tmp_path, {"type": "autoregressive_text", "lm_component": "language_model",
                              "head_component": "lm_head"})
    kw = dict(attention_operands="narrowest", has_native_bf16=False, stores_fp64=False)
    on = runtime_widths(_head_graph(), "float16", "compiled", contract=conservative_contract("test"), **kw)
    assert ("wt", 4) in on.casts.get("mm::0", []), on.casts                # the copy exists where AMP is on
    head = plan_time_contract(tmp_path, "lm_head", _head_graph(), "float16", fb)
    assert head.amp is False
    off = runtime_widths(_head_graph(), "float16", "compiled", contract=head, **kw)
    assert not off.casts.get("mm::0"), off.casts
    assert plan_time_contract(tmp_path, "language_model", None, "bfloat16", fb).amp is True
