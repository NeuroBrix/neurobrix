"""An expert-store decode step with a card-held tail runs its store-served MoE ops directly and replays every stretch
between them and the tail, each segment with the slots it reads and does not produce (S3, 2026-10-28: Qwen3-30B-A3B on
4 V100, 17 segments, 8 direct; steady step 84 -> 79 ms, text identical). No card."""
from types import SimpleNamespace

from neurobrix.triton.sequence import TritonSequence


def _op(t, ins, outs, uid):
    return SimpleNamespace(op_type=t, all_input_slots=tuple(ins), output_slots=tuple(outs), op_uid=uid)


def test_the_store_moe_ops_split_the_step_and_each_segment_names_its_boundary():
    seq = TritonSequence.__new__(TritonSequence)
    # slots: 0-1 weights, 2 input, 3.. intermediates
    seq._num_weights, seq._num_inputs = 2, 1
    seq._ops = [_op("aten::mm", [2, 0], [3], "a"),                  # 0
                _op("custom::moe_fused", [3], [4], "m0"),          # 1  store-served
                _op("aten::add", [4, 3, 1], [5], "b"),             # 2
                _op("custom::moe_fused", [5], [6], "m1"),          # 3  store-served
                _op("aten::mul", [6], [7], "c"),                   # 4  tail from here
                _op("custom::moe_fused", [7], [8], "m2")]          # 5  held on another card
    seq.dag = {"component_name": "model", "ops": {
        "m0": {"attributes": {"expert_gate_weight_ids": ["g0"]}},
        "m1": {"attributes": {"expert_gate_weight_ids": ["g1"]}},
        "m2": {"attributes": {"expert_gate_weight_ids": ["g2"]}}}}
    seq._expert_cards = {"g2": ("cuda:1", ())}
    seq._expert_store = SimpleNamespace(device_decode=False)
    segs = seq._expert_segments()
    assert [(k, a, b, bnd) for k, a, b, bnd, _ in segs] == [
        ("replay", 0, 1, ()), ("direct", 1, 2, ()), ("replay", 2, 3, (3, 4)), ("direct", 3, 4, ()), ("tail", 4, 6, (6,))]
    assert [i for i, s in enumerate(segs[2][4]) if not s] == [2]


def test_a_store_whose_residency_runs_on_the_card_replays_the_whole_step():
    seq = TritonSequence.__new__(TritonSequence)
    seq._num_weights, seq._num_inputs = 2, 1
    seq._ops = [_op("aten::mm", [2, 0], [3], "a"), _op("custom::moe_fused", [3], [4], "m0"),
                _op("aten::mul", [4], [5], "c")]
    seq.dag = {"component_name": "model", "ops": {"m0": {"attributes": {"expert_gate_weight_ids": ["g0"]}}}}
    seq._expert_cards = {}
    seq._expert_store = SimpleNamespace(device_decode=True)
    segs = seq._expert_segments()
    assert [(k, a, b) for k, a, b, _bnd, _skip in segs] == [("tail", 0, 3)]


def _make_segmented_step(monkeypatch, *, num_layers=3, start_len=10):
    """Build a minimal 3-segment decode step (head with layer 0, direct MoE, tail with layers 1..N-1) wired to a real
    TritonAttentionInterceptor and fake PagedKVCache, running through _run_expert_tail and replay.maybe_run."""
    from neurobrix.triton import replay as _replay
    from neurobrix.triton.kv_cache import TritonAttentionInterceptor

    class _FakePagedCache:
        num_kv_heads = 2

        def __init__(self, n_layers, length):
            self.num_layers = n_layers
            self.length = length
            self.lens = [length] * n_layers

        def decode_layer(self, layer_idx):
            self.lens[layer_idx] += 1
            if layer_idx == self.num_layers - 1:
                self.length += 1

        def replay_host_mark(self):
            return self.length

        def replay_advance(self):
            self.length += 1

        def replay_restore(self):
            self.lens = [self.length] * self.num_layers

        def replay_lens_snapshot(self):
            return list(self.lens)

        def replay_lens_restore(self, snap):
            self.lens = list(snap)

    cache = _FakePagedCache(num_layers, start_len)
    att = TritonAttentionInterceptor(cache)
    att._call_count = 0
    seen_direct_layers = []

    def _run_attention():
        layer_idx = att._call_count % cache.num_layers
        att._call_count += 1
        cache.decode_layer(layer_idx)
        seen_direct_layers.append(layer_idx)

    # 3 segments: segment 0 = head (layer 0), segment 1 = direct MoE, segment 2 = tail (layers 1..num_layers-1)
    segments = [
        ("replay", 0, 1, (), [False, True, True]),
        ("direct", 1, 2, (), [True, False, True]),
        ("tail", 2, 3, (), [True, True, False]),
    ]

    seq = object.__new__(TritonSequence)
    seq.dag = {"component_name": "model", "output_tensor_ids": []}
    seq.device_idx, seq._is_multi_device = None, True
    seq._ops = [_op("attn", [], [], "h0"), _op("custom::moe_fused", [], [], "m0"), _op("attn", [], [], "t0")]
    seq._num_weights, seq._num_inputs = 0, 0
    seq._arena = []
    seq._tid_to_slot = {}
    seq._replay_state_owners = (att,)
    seq._expert_segments = lambda: segments
    seq._the_replayed_weights_are_the_bound_ones = lambda: None

    def _run_segment_direct(skip_kills, pre_op_callback):
        if not seq._run_skip[0]:
            _run_attention()
        if not seq._run_skip[2]:
            for _ in range(num_layers - 1):
                _run_attention()

    seq._run_single_device = _run_segment_direct
    seq._run_multi_device = _run_segment_direct

    monkeypatch.setattr(_replay, "signature", lambda s: ("seg", s._replay_segment))
    monkeypatch.setattr(_replay, "_seed_autotune_once", lambda: None)
    monkeypatch.setattr(_replay, "_output_hashes", lambda s: ("ok",))
    monkeypatch.setattr(_replay, "_sync_verify_rng", lambda s, seed=None: 0)

    class _StubPlan(_replay.FrozenPlan):
        def __init__(self, layer_indices, advances):
            self.extra_scan = ()
            self.launches = len(layer_indices)
            self.advances = advances
            self._layer_indices = layer_indices

        def replay(self, _arena):
            for idx in self._layer_indices:
                cache.lens[idx] += 1

    def _make_plan(layer_indices):
        # Record exact host mark delta as maybe_run does during RECORD
        saved_len, saved_count, saved_lens = cache.length, att._call_count, list(cache.lens)
        before = att.replay_host_mark()
        for idx in layer_indices:
            att._call_count += 1
            if idx == num_layers - 1:
                cache.length += 1
        advances = {0: (before, att.replay_host_mark())}
        cache.length, att._call_count, cache.lens = saved_len, saved_count, saved_lens
        return _StubPlan(layer_indices, advances)

    return seq, att, cache, seen_direct_layers, _make_plan


def test_replayed_head_before_direct_tail_counts_its_attention_layer(monkeypatch):
    seq, att, cache, seen_direct_layers, make_plan = _make_segmented_step(monkeypatch, num_layers=3, start_len=10)
    seq._replay_plans = {("seg", 0): make_plan([0]), ("seg", 2): "UNREPLAYABLE"}

    seq._run_expert_tail(False, None)

    assert seen_direct_layers == [1, 2], "direct tail must see layers 1..last, never shifted back to 0"
    assert (att._call_count, cache.length) == (3, 11)
    assert cache.lens == [11, 11, 11]


def test_replayed_head_and_replayed_tail_advance_full_calls_and_one_position(monkeypatch):
    seq, att, cache, seen_direct_layers, make_plan = _make_segmented_step(monkeypatch, num_layers=3, start_len=10)
    seq._replay_plans = {("seg", 0): make_plan([0]), ("seg", 2): make_plan([1, 2])}

    seq._run_expert_tail(False, None)

    assert seen_direct_layers == []
    assert (att._call_count, cache.length) == (3, 11)
    assert cache.lens == [11, 11, 11]


def test_verified_head_before_direct_tail_counts_its_attention_once_then_replays(monkeypatch):
    from neurobrix.triton import replay as _replay

    seq, att, cache, seen_direct_layers, make_plan = _make_segmented_step(monkeypatch, num_layers=3, start_len=10)
    head_plan = make_plan([0])
    seq._replay_plans = {("seg", 0): ("VERIFY", head_plan), ("seg", 2): "UNREPLAYABLE"}

    # Step 1: head verifies (replays, rewinds device lens, runs normal once), tail runs directly
    seq._run_expert_tail(False, None)
    assert isinstance(seq._replay_plans[("seg", 0)], _replay.FrozenPlan)
    assert seen_direct_layers == [0, 1, 2]
    assert (att._call_count, cache.length) == (3, 11)
    assert cache.lens == [11, 11, 11]

    # Step 2: head replays, tail still runs directly
    seen_direct_layers.clear()
    seq._run_expert_tail(False, None)
    assert seen_direct_layers == [1, 2]
    assert (att._call_count, cache.length) == (6, 12)
    assert cache.lens == [12, 12, 12]
