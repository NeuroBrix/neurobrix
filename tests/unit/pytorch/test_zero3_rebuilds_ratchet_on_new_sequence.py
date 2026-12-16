"""PyTorch Zero3 rebuilds and re-primes its ratchet when executor._compiled_seq is replaced."""
from types import SimpleNamespace
import torch

from neurobrix.pytorch.strategies.zero3 import Zero3Strategy


class _FakeSeq:
    def __init__(self):
        self.marked_dev = None
        self.weightless_dev = None
        self._arena = []

    def get_op_blocks(self):
        return {-1: {"ops": [0], "weight_slots": []}}

    def mark_cpu_weighted_ops_for_transfer(self, dev):
        self.marked_dev = dev
        return 1

    def override_weightless_op_devices(self, dev):
        self.weightless_dev = dev


def test_pytorch_zero3_rebuilds_and_reprimes_when_compiled_seq_changes():
    strat = Zero3Strategy(SimpleNamespace(allocations={"model": {"device": "zero3:cuda:0"}}, hardware_profile=None))
    strat.exec_device = "cuda:0"
    seq1 = _FakeSeq()
    seq2 = _FakeSeq()
    ex = SimpleNamespace(_compiled_seq=seq1, _weights={})
    strat._install("model", ex)

    # Pass 1 primes seq1
    ex._persistent_pre_op_callback(0, None)
    assert seq1.marked_dev == torch.device("cuda:0")
    assert seq1.weightless_dev == torch.device("cuda:0")
    assert strat._ratchet["model"]["seq"] is seq1

    # End of pass 1 sets fresh_pass=True; calibration+fusion replaces _compiled_seq with seq2
    ex._post_run_hook()
    ex._compiled_seq = seq2

    # Pass 2 MUST detect seq2 is not seq1, rebuild ratchet, and prime seq2
    ex._persistent_pre_op_callback(0, None)
    assert strat._ratchet["model"]["seq"] is seq2
    assert seq2.marked_dev == torch.device("cuda:0")
    assert seq2.weightless_dev == torch.device("cuda:0")


def test_graph_executor_recomputes_op_devices_when_interceptors_dirty():
    from neurobrix.core.runtime.graph_executor import GraphExecutor

    class _StubSeq:
        def __init__(self):
            self.compute_calls = 0
            self.run_calls = 0

        def bind_weights(self, wm):
            pass

        def compute_op_devices(self):
            self.compute_calls += 1

        def bind_inputs(self, im):
            pass

        def run(self, **kw):
            self.run_calls += 1

        def gather_outputs(self, ids):
            return {}

    new_seq = _StubSeq()
    ex = GraphExecutor.__new__(GraphExecutor)
    ex._compiled_seq = _StubSeq()
    ex._interceptors_dirty = True
    ex._devices_computed = True
    ex._weights_bound = True
    ex._dag = {"tensors": {}}
    ex._weights = {}
    ex._ctx = SimpleNamespace(inputs={}, weights={}, output_tensor_ids=[], outputs={}, tensor_store={})
    ex._persistent_tensor_ids = ()
    ex._symbolic_shapes_enabled = False
    ex._shape_resolver = None
    ex._pre_op_callback = None
    ex.decode_step = False
    ex.prefill_step = False
    ex._persistent = False
    ex._compiled_exec_count = 0
    ex._torch_side = lambda: SimpleNamespace(compile_execution_sequence=lambda inst: setattr(inst, "_compiled_seq", new_seq))
    ex._reconcile_weight_keys = lambda: None
    ex._bind_fp32_constants = lambda: None
    ex._graph_input_tids = lambda tensors: []
    ex._drop_handed_inputs = lambda im, ci: None

    ex._execute_compiled_graph()
    assert new_seq.compute_calls == 1
    assert new_seq.run_calls == 1
    assert ex._devices_computed is True
