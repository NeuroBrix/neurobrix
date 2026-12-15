"""zero3 admission and the grant are ONE decision (`zero3_window.expert_store_takes`, both Prism twins): a routed
component is charged its expert store's floor only when the grant will serve it as a store - its dense part and the
widest `top_k` experts fit the room and its whole weight does not. Before, admission charged the lesser of the window
and that floor whatever the room: a routed component whose floor overflowed the room (or whose whole weight fit it)
was admitted at the floor, the grant did not convert it, and `zero3_grant_mb` gave it no residency and a window over
the room - out of memory at run with no refusal.

What each test would do if the code were wrong: the routed component is charged its floor where the grant keeps it
zero3 (red); admission and the grant disagree on a room (red); a call site that does not pass the room the grant reads
(red)."""
from __future__ import annotations

import importlib
import inspect
from types import SimpleNamespace as NS

import pytest

MB = 1024 * 1024
BRANCHES = ("pytorch", "triton")
WINDOW, DENSE_FLOOR, WEIGHT = 8000.0, 700.0, 20500.0


def _blocks(n=5, block_mb=4000.0):
    return {"blocks": {i: [f"b.{i}"] for i in range(n)}, "block_sizes": {i: block_mb for i in range(n)},
            "non_block_keys": [], "key_sizes": {f"b.{i}": int(block_mb * MB) for i in range(n)},
            "key_dtypes": {f"b.{i}": "float16" for i in range(n)}}


def _solver(branch):
    mod = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    s = mod.PrismSolver()
    s._mode = "triton" if branch == "triton" else "compiled"
    s._component_dtypes = {"moe": "float16"}
    s._parse_blocks = lambda c, n: _blocks()
    layers = [NS(stacked=False, top_k=2, expert_bytes=int(100 * MB), n_experts=40, block=i) for i in range(5)]
    s._expert_topology = {"moe": NS(layers=layers, routed_bytes=int(20000 * MB))}
    return s, mod, importlib.import_module(f"neurobrix.{branch}.prism.zero3_window")


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("room", [600.0, WEIGHT, 25000.0])
def test_a_routed_component_the_store_does_not_take_is_charged_its_window(branch, room):
    s, _, zw = _solver(branch)
    floor = s._expert_store_floor("moe", WEIGHT, 1.0)
    assert zw.zero3_admission_mb(s._zero3_window_mb(None, "moe"), floor, room, WEIGHT) == pytest.approx(WINDOW)
    assert s._expert_store_budget("moe", WEIGHT, room, 1.0) is None


@pytest.mark.parametrize("branch", BRANCHES)
def test_its_window_over_the_room_is_refused_not_granted(branch):
    """3 000 MB usable, 2 400 MB of activations: a 600 MB room under the 700 MB floor. Admitted, the grant would keep
    nothing resident and stream an 8 000 MB window through 600 MB; admission charges that window and refuses, and the
    grant, given that room, refuses that window by name."""
    s, _, zw = _solver(branch)
    usable, activations = 3000.0, 2400.0
    room = usable - activations
    charged = zw.zero3_admission_mb(s._zero3_window_mb(None, "moe"), s._expert_store_floor("moe", WEIGHT, 1.0),
                                    room, WEIGHT)
    assert activations + charged > usable
    with pytest.raises(zw.Zero3GrantRefused, match="8000 MB window and its room there is 600 MB"):
        zw.zero3_grant_mb(_blocks(), room, WEIGHT, "'moe'")    # admitted, its grant refuses it by name too


@pytest.mark.parametrize("branch", BRANCHES)
def test_admission_and_the_grant_agree_on_every_room(branch):
    s, _, zw = _solver(branch)
    floor = s._expert_store_floor("moe", WEIGHT, 1.0)
    for room in (0.0, 699.0, 700.0, 2500.0, 20499.0, 20500.0, 30000.0):
        converts = s._expert_store_budget("moe", WEIGHT, room, 1.0) is not None
        charged = zw.zero3_admission_mb(s._zero3_window_mb(None, "moe"), floor, room, WEIGHT)
        assert charged == pytest.approx(DENSE_FLOOR if converts else WINDOW), room
        assert converts == zw.expert_store_takes(floor, room, WEIGHT), room


@pytest.mark.parametrize("branch", BRANCHES)
def test_both_admissions_pass_the_room_and_the_grant_reads_the_one_predicate(branch):
    _, mod, _ = _solver(branch)
    place = inspect.getsource(mod.PrismSolver._place_component)
    live = "self._live_activation_mb(mem)" if branch == "pytorch" else "self._live_activation_mb(mem, largest)"   # the Triton arena factor reads the card
    assert "zero3_admission_mb(self._zero3_window_mb(container, comp_name), self._expert_store_floor(comp_name, " \
           f"real_weight, cost_mult), usable - {live}, real_weight)" in place
    z3 = inspect.getsource(mod.PrismSolver._try_zero3)
    assert "self._usable_mb(largest) - mem.activation_mb, mem.weight_mb * _mult)" in z3
    # the grant's store budget is the library of the twin's expert topology (`expert_topology.expert_store_budget`)
    topo = importlib.import_module(f"neurobrix.{branch}.prism.expert_topology")
    assert "expert_store_budget(" in inspect.getsource(mod.PrismSolver._expert_store_budget)
    assert "expert_store_takes(floor, room_mb, weight_mb)" in inspect.getsource(topo.expert_store_budget)
