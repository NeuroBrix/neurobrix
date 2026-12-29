"""A graph spread over several cards replays by default, like a graph on one. No card: a small machine stands in for the
library's recorder. A launch or a copy issued while another card is selected fails, as it does on the hardware; a recorded
launch rewrites the very tensors it was recorded with; a replay leaves the recorded step's view in the arena."""
from types import SimpleNamespace

import pytest

from neurobrix.triton import replay as _replay
from neurobrix.triton.sequence import TritonSequence

MB = 2 ** 20


class _Tensor:
    shape, nbx_dtype = (4,), 1

    def __init__(self, value, card, slab=None):
        self.v, self.slab = value, slab
        self.device = SimpleNamespace(index=card, kind="cuda")

    def numel(self):
        return 4


class _Slab:
    def __init__(self, size, card):
        self.size, self.dev_idx, self.asked, self.retired = size, card, 0, False

    @property
    def shortfall(self):
        return max(0, self.asked - self.size)

    def retire(self):
        self.retired = True


class _Machine:
    """The cards, the recorder and the slabs."""

    def __init__(self):
        self.card, self.recording, self.records = 0, None, []
        self.free = {0: 1000 * MB, 1: 1000 * MB, 2: 1000 * MB}
        self.measured, self.recorded, self.plans, self.slabs_made = 0, 0, [], []

    def select(self, card):
        self.card = card

    def on_card(self, *tensors):
        for t in tensors:
            assert t.device.index == self.card, f"card {self.card} is selected, the tensor is on {t.device.index}"

    def copy_into(self, frozen, new):
        self.on_card(frozen, new)
        frozen.v = new.v

    def copy(self, t):
        self.on_card(t)
        return _Tensor(t.v, t.device.index)

    def launch(self, fn, card, args, nbytes):
        assert card == self.card
        out = _Tensor(None, card)
        if self.recording is not None:
            slab = self.recording.get(card)
            assert slab is not None, f"card {card} has no slab"
            slab.asked += nbytes
            out.slab = slab
            if _replay.STATE.rec_dev != card:
                self.records.append(("d", card))
                _replay.STATE.rec_dev = card
            self.records.append(("k", (fn, card, args, out)))
        out.v = fn(*[a.v for a in args])
        return out

    # the library's `frozen_plan()` calls the engine makes
    def measure(self, run, device_idx):
        self.measured += 1
        run()
        return 4 * MB, {1: 6 * MB}, 5 * MB

    def slabs(self, nbytes, device_idx, others):
        home = _Slab(nbytes, device_idx)
        rest = {d: _Slab(b, d) for d, b in others.items()}
        self.slabs_made.append({device_idx: home, **rest})
        return home, rest

    def record(self, run, slab, others, arena=None, input_slots=()):
        self.recorded += 1
        self.recording, self.records, failed = {slab.dev_idx: slab, **others}, [], None
        try:
            run()
        except RuntimeError as e:
            failed = e
        slabs, self.recording = self.recording, None
        return self.records, failed, "a slab was too small" if any(s.shortfall for s in slabs.values()) else None

    def room_for(self, dev, slab, verify):
        return slab + verify <= self.free[dev], self.free[dev]


@pytest.fixture
def machine(monkeypatch, tmp_path):
    m = _Machine()

    class _Plan(_replay.FrozenPlan):
        __slots__ = ("scan",)

        def __init__(self, records, slab, arena, input_slots, scan_limit=None, extra_scan=(), scan_slots=None):
            self.records, self.slab, self.arena_snapshot = records, slab, list(arena)
            self.frozen_inputs = {s: arena[s] for s in input_slots}
            self.scan_slots, self.extra_scan, self.scan_limit = scan_slots, tuple(extra_scan), scan_limit
            self.launches = sum(t == "k" for t, _ in records)
            self.actions, self.output_slots, self.graph, self.kept = len(records), (), None, ()
            m.plans.append(self)

        def replay(self, arena):
            bound = range(self.scan_limit) if self.scan_slots is None else self.scan_slots
            for sl in (*bound, *self.extra_scan):
                if arena[sl] is not self.arena_snapshot[sl]:
                    if sl in self.extra_scan:           # copied from its own card
                        m.select(self.arena_snapshot[sl].device.index)
                    m.copy_into(self.arena_snapshot[sl], arena[sl])
            for tag, rec in self.records:
                if tag == "d":
                    m.select(rec)
                    continue
                fn, card, args, out = rec
                assert card == m.card, f"a launch of card {card} replayed on card {m.card}"
                out.v = fn(*[a.v for a in args])
            arena[:] = self.arena_snapshot
            for sl in self.output_slots:
                arena[sl] = m.copy(arena[sl])

    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path))
    for name in ("NBX_REPLAY_TUPLE_CENSUS", "NBX_REPLAY_ONLY", "NBX_REPLAY_VERIFY_EVERY", "NBX_REPLAY_GRAPH_DUMP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_replay, "FrozenPlan", _Plan)
    for name in ("measure", "slabs", "record", "room_for"):
        monkeypatch.setattr(_replay.FP, name, getattr(m, name))
    monkeypatch.setattr(_replay.FP, "values_sha256", lambda t: (m.on_card(t), str(t.v))[1])
    monkeypatch.setattr(_replay.FP, "carved_from", lambda t, slab: t.slab is slab)
    monkeypatch.setattr(_replay, "_heap_copy", m.copy)
    monkeypatch.setattr(_replay, "_copy_into", m.copy_into)
    monkeypatch.setattr(_replay, "_seed_autotune_once", lambda: None)
    monkeypatch.setattr(_replay, "_install_seams", lambda: None)
    monkeypatch.setattr("nbxtensor.tuning.capture_autotune", lambda: None)
    monkeypatch.setattr(_replay._nbx_device, "select", m.select)
    monkeypatch.setattr(_replay._nbx_device, "select_for_launch", m.select)
    monkeypatch.setattr(_replay._nbx_device, "current", lambda: m.card)
    monkeypatch.setattr(_replay.STATE, "rec_dev", None, raising=False)
    return m


def _op(kind, ins, out, uid, card, fn, nbytes=MB):
    return SimpleNamespace(op_type=kind, all_input_slots=tuple(ins), output_slots=(out,), op_uid=uid, device_idx=card,
                           fn=fn, nbytes=nbytes, weight_input_slots=tuple(s for s in ins if s < 2))


# slots: weights 0 (card 0) and 1 (card 1), inputs 2 and 3, then what the ops make
def _ops():
    return [_op("aten::mul", (2, 0), 4, "a", 0, lambda x, w: x * w),
            _op("aten::add", (4, 1), 5, "b", 1, lambda x, w: x + w),
            _op("aten::add", (4, 3), 6, "c", 0, lambda x, y: x + 10 * y),
            _op("aten::mul", (5, 1), 7, "d", 1, lambda x, w: x * w + 1)]


def _sequence(m, ops=None, outputs=("t6", "t7")):
    seq = object.__new__(TritonSequence)
    seq._ops = ops or _ops()
    seq._num_weights, seq._num_inputs = 2, 2
    seq._arena = [_Tensor(3, 0), _Tensor(5, 1)] + [None] * 6
    seq._tid_to_slot = {f"t{i}": i for i in range(8)}
    seq.dag = {"component_name": "graph", "output_tensor_ids": list(outputs), "ops": {}}
    seq.device_idx = 0
    seq._op_uid_interceptors, seq._op_interceptors, seq._symbol_resolver = {}, {}, None
    seq._is_multi_device = seq._several_cards = True
    seq._has_host_weights, seq._run_skip = False, None

    def run(_skip_kills=False, _callback=None):
        skip, card = seq._run_skip or [False] * len(seq._ops), seq.device_idx      # the loop starts from its own card
        for op, skipped in zip(seq._ops, skip):
            if skipped:
                continue
            if op.device_idx != card:
                card = op.device_idx
                m.select(card)
            args = []
            for sl in op.all_input_slots:
                t = seq._arena[sl]
                if t.device.index != op.device_idx:     # moved by a launch of the card that reads it
                    t = m.launch(lambda v: v, op.device_idx, [t], MB)
                args.append(t)
            seq._arena[op.output_slots[0]] = m.launch(op.fn, op.device_idx, args, op.nbytes)

    seq._run_multi_device = run
    seq._run_single_device = lambda *_a: pytest.fail("a graph on several cards ran the single-card loop")
    return seq


def _bind(seq, step):
    seq._arena[2:] = [_Tensor(step + 2, 0), _Tensor(7 * step + 1, 0)] + [None] * 4


def _expected(step):
    x = (step + 2) * 3
    return [x + 10 * (7 * step + 1), (x + 5) * 5 + 1]


def _step(m, seq, step, leave=1):
    """One run of `seq`, handled by the replay; its outputs. The step before left card `leave` selected."""
    _bind(seq, step)
    m.select(leave)
    assert _replay.maybe_run(seq, False, None)
    return [seq._arena[s] for s in (6, 7)]


def _state(seq):
    (state,) = seq._replay_plans.values()
    return state


def test_every_step_gives_the_normal_path_s_values_and_the_third_run_on_replays(machine):
    seq, kept = _sequence(machine), []
    for step in range(7):
        out = _step(machine, seq, step)
        assert [t.v for t in out] == _expected(step), f"step {step}"
        kept.append(out)
    assert isinstance(_state(seq), _replay.FrozenPlan)
    assert (machine.measured, machine.recorded) == (1, 1)
    # what a caller kept of a step is its own: no later replay rewrites it
    assert [[t.v for t in out] for out in kept] == [_expected(s) for s in range(7)]
    assert all(t.slab is None for out in kept for t in out)


def test_a_constant_sliced_again_at_each_step_on_another_card_is_copied_from_that_card(machine):
    seq = _sequence(machine)
    for step in range(6):
        _bind(seq, step)
        seq._arena[1] = _Tensor(5 + step, 1)
        assert _replay.maybe_run(seq, False, None)
        x, w = (step + 2) * 3, 5 + step
        assert seq._arena[7].v == (x + w) * w + 1, f"step {step}"
    assert isinstance(_state(seq), _replay.FrozenPlan)


def test_each_recording_states_the_card_of_its_first_launch(machine):
    _replay.STATE.rec_dev = 0          # an earlier recording ended on this sequence's own card
    seq = _sequence(machine)
    for step in range(2):
        _step(machine, seq, step)
    assert machine.plans[0].records[0] == ("d", 0)


def test_a_plan_that_differs_on_one_card_only_is_refused(machine):
    drift = iter(range(100))
    ops = _ops()
    ops[3].fn = lambda x, w: x * w + next(drift)       # a state no guard sees, on the second card
    seq = _sequence(machine, ops)
    for step in range(3):
        _step(machine, seq, step)
    assert _state(seq) == "UNREPLAYABLE"


def test_each_card_has_its_own_slab_and_a_warm_process_reads_every_size_back(machine):
    seq = _sequence(machine)
    for step in range(2):
        _step(machine, seq, step)
    assert {d: s.size for d, s in machine.slabs_made[0].items()} == {0: 4 * MB, 1: 6 * MB}
    assert {d: s.size for d, s in _state(seq)[1].other_slabs.items()} == {1: 6 * MB}

    warm = _sequence(machine)
    for step in range(4):
        assert [t.v for t in _step(machine, warm, step)] == _expected(step)
    assert machine.measured == 1
    assert {d: s.size for d, s in machine.slabs_made[1].items()} == {0: 4 * MB, 1: 6 * MB}
    assert isinstance(_state(warm), _replay.FrozenPlan)


def test_a_card_that_allocated_nothing_when_measured_still_has_a_slab(machine, monkeypatch):
    monkeypatch.setattr(_replay.FP, "measure", lambda run, _d: (run(), (4 * MB, {}, 4 * MB))[1])
    seq = _sequence(machine)
    for step in range(4):
        assert [t.v for t in _step(machine, seq, step)] == _expected(step)
    # its first slab was the least one, too small: the retry took what the recording asked for
    assert [made[1].size for made in machine.slabs_made] == [_replay._LEAST_SLAB, 3 * MB]


def test_a_slab_too_small_on_another_card_is_sized_again_and_its_outputs_leave_it(machine):
    ops = _ops()
    ops[3].nbytes = 9 * MB
    seq = _sequence(machine, ops)
    _step(machine, seq, 0)
    out = _step(machine, seq, 1)
    assert [t.v for t in out] == _expected(1) and all(t.slab is None for t in out)
    assert all(s.retired for s in machine.slabs_made[0].values())
    for step in range(2, 6):
        assert [t.v for t in _step(machine, seq, step)] == _expected(step)
    assert {d: s.size for d, s in machine.slabs_made[1].items()} == {0: 4 * MB, 1: 11 * MB}
    assert isinstance(_state(seq), _replay.FrozenPlan)


@pytest.mark.parametrize("full", [0, 1])
def test_a_card_without_room_keeps_the_whole_graph_on_the_normal_path(machine, full):
    machine.free[full] = 8 * MB        # slab and verify pass: 9 MB on the first card, 12 MB on the second
    seq = _sequence(machine)
    _step(machine, seq, 0)
    _bind(seq, 1)
    assert not _replay.maybe_run(seq, False, None)
    assert _state(seq) == "UNREPLAYABLE" and not machine.slabs_made


def test_weights_the_host_holds_keep_the_normal_path_but_not_a_tail_after_its_head(machine):
    seq = _sequence(machine)
    seq._has_host_weights = True
    _bind(seq, 0)
    assert _replay.signature(seq) is None and not _replay.maybe_run(seq, False, None)
    seq._tail_replay = True
    assert _replay.signature(seq) is not None


def test_each_card_s_generator_starts_both_passes_of_the_comparison(machine, monkeypatch):
    seeded = []
    monkeypatch.setattr(_replay.nbxtensor, "manual_seed", lambda s, device=None: seeded.append((s, device)))
    monkeypatch.setattr(_replay._nbx_device, "gpu_backend", lambda: "cuda")
    seq = _sequence(machine)
    assert _replay._sync_verify_rng(seq) is None and not seeded
    seq._replay_has_nondet = True
    seed = _replay._sync_verify_rng(seq)
    assert _replay._sync_verify_rng(seq, seed) == seed
    assert seeded == [(seed, "cuda:0"), (seed, "cuda:1")] * 2


def test_the_step_slab_of_one_card_never_serves_a_graph_on_several(machine):
    ticks = []
    seq = _sequence(machine)
    seq.__dict__["_stabilizer"] = stab = SimpleNamespace(runs=0)

    def tick(card):
        stab.runs += 1
        ticks.append((stab.runs, card))

    stab.tick = tick
    for card in (0, 1, 0, 1, 0):
        machine.select(card)
        _replay._stabilize_tick(seq)
    assert ticks == [(1, 0), (1, 1), (1, 0), (1, 1), (1, 0)]
    seq._several_cards = False
    _replay._stabilize_tick(seq)
    _replay._stabilize_tick(seq)
    assert [r for r, _ in ticks[-2:]] == [2, 3]


# --- a decode step replayed in segments --------------------------------------------------------------------------------
#: (the first op, the end, the intermediates it reads and does not make); the third op reads the first one's result and
#: an input that no earlier segment reads
_SEGMENTS = [(0, 1, ()), (1, 2, (4,)), (2, 4, (4, 5))]


def _segmented(machine, ops=None, segments=_SEGMENTS):
    seq = _sequence(machine, ops)
    n = len(seq._ops)
    seq._expert_segments = lambda: [("tail" if b == n else "replay", a, b, bnd, [not a <= i < b for i in range(n)])
                                    for a, b, bnd in segments]
    seq._the_replayed_weights_are_the_bound_ones = lambda: None
    return seq


def _segmented_step(machine, seq, step):
    _bind(seq, step)
    machine.select(1)
    seq._run_expert_tail(False, None)
    return [seq._arena[s].v for s in (6, 7)]


def test_a_step_in_segments_gives_the_normal_path_s_values_at_every_step(machine):
    seq = _segmented(machine)
    for step in range(8):
        assert _segmented_step(machine, seq, step) == _expected(step), f"step {step}"
    assert len(seq._replay_plans) == 3
    assert all(isinstance(p, _replay.FrozenPlan) for p in seq._replay_plans.values())
    assert seq._replay_extra_scan == () and not seq._tail_replay and seq._replay_segment is None


def test_a_replayed_segment_leaves_the_values_of_the_others_as_they_are(machine):
    """The first segment keeps the normal path, a new buffer each step; the second replays without reading it."""
    ops, last = _ops(), []

    def drifting(x, w):
        last.append(x * w + 100 * len(last))
        return last[-1]

    ops[0].fn = drifting
    ops[1] = _op("aten::add", (2, 1), 5, "b", 1, lambda x, w: x + w)       # does not read the first segment's result
    seq = _segmented(machine, ops, [(0, 1, ()), (1, 2, ()), (2, 4, (4, 5))])
    for step in range(8):
        assert _segmented_step(machine, seq, step) == [last[-1] + 10 * (7 * step + 1), (step + 7) * 5 + 1], step
    assert [isinstance(p, _replay.FrozenPlan) for p in seq._replay_plans.values()] == [False, True, True]


def test_a_segment_scans_its_weights_and_every_input_of_the_request(machine):
    seq = _segmented(machine)
    for step in range(2):
        _segmented_step(machine, seq, step)
    assert [p.scan_slots for p in machine.plans] == [(0, 2, 3), (1, 2, 3), (1, 2, 3)]
    assert [p.extra_scan for p in machine.plans] == [(), (4,), (4, 5)]


def test_a_segment_is_compared_on_what_it_hands_to_the_next_ones(machine):
    seq = _segmented(machine)
    _bind(seq, 0)
    seq._run_multi_device()
    seq._tail_replay = True
    named = []
    for _kind, _a, _b, _bnd, skip in seq._expert_segments():
        seq._run_skip = skip
        named.append({k: v for k, v in _replay._output_hashes(seq).items() if k.startswith("slot")})
    assert named == [{"slot 4": "6"}, {"slot 5": "11"}, {"slot 6": "16", "slot 7": "56"}]


def test_a_segment_that_differs_is_refused_and_the_others_still_replay(machine):
    drift = iter(range(100))
    ops = _ops()
    ops[1].fn = lambda x, w: x + w + next(drift)       # no graph output shows it in this segment
    seq = _segmented(machine, ops)
    for step in range(5):
        _segmented_step(machine, seq, step)
    assert [isinstance(p, _replay.FrozenPlan) for p in seq._replay_plans.values()] == [True, False, True]


def test_the_normal_path_starts_from_the_sequence_s_card(machine):
    seq = _sequence(machine)
    seq._is_multi_device = True
    _bind(seq, 0)
    machine.select(1)
    seq._run_op_by_op(False, None, None)
    assert [seq._arena[s].v for s in (6, 7)] == _expected(0)


# --- which cards the ops run on ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("second, several, host", [("cuda", True, False), ("cpu", False, True)])
def test_a_host_weight_is_no_second_card(second, several, host):
    seq = object.__new__(TritonSequence)
    seq._arena = [_Tensor(3, 0), _Tensor(5, 1 if second == "cuda" else 0)] + [None] * 6
    seq._arena[1].device.kind = second
    seq._ops, seq.device_idx = _ops(), 0
    seq._num_weights, seq._num_inputs = 2, 2
    try:
        seq.compute_op_devices()
    except AttributeError:
        pass        # the transfer marks that follow read more of a real sequence than this test gives
    assert (seq._is_multi_device, seq._several_cards, seq._has_host_weights) == (True, several, host)
