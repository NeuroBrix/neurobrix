"""A run's KV cache is granted from the room its plan leaves, to the byte: the request's positions at least, the
package's bound at most, never a position past the room. What a plan keeps back beside it is the solver's, in the
capacity the room is counted from (`PrismSolver._kv_capacity_bytes`).

What this test does if the code is wrong: the growth cell fails when the cache takes more than the room or stops short
of it; the floor cell when the request's positions are refused in a room that holds them, or granted one byte short;
the refusal cell when the sentence stops saying the positions, the cache they need and the room.
"""
import pytest

from neurobrix.core.state.price import kv_cache_size

KV = {"kind": "kv", "layers": 28, "kv_heads": 4, "k_dim": 128, "v_dim": 128, "window": 32768}
TOKEN = 28 * 4 * 256 * 2
MIB = 1024 * 1024


def test_the_growth_stops_at_the_room():
    size = kv_cache_size(KV, TOKEN, 8192, 532, False, 100 * MIB, floor_max_tokens=5)
    assert size["max_cache_len"] == (100 * MIB) // TOKEN and size["memory_bytes"] <= 100 * MIB
    assert kv_cache_size(KV, TOKEN, 8192, 532, False, 3072 * MIB, floor_max_tokens=5)["max_cache_len"] == 8192 + 532


def test_the_floor_is_granted_from_the_whole_room():
    floor = 5 + 532
    assert kv_cache_size(KV, TOKEN, 8192, 532, False, floor * TOKEN, floor_max_tokens=5)["max_cache_len"] == floor
    with pytest.raises(RuntimeError, match="KV cache budget too small"):
        kv_cache_size(KV, TOKEN, 8192, 532, False, floor * TOKEN - 1, floor_max_tokens=5)


@pytest.mark.parametrize("room", [100 * MIB, 0, -5 * MIB])
def test_a_floor_past_the_room_is_refused_by_one_sentence(room):
    floor = 4096 + 158
    with pytest.raises(RuntimeError) as refused:
        kv_cache_size(KV, TOKEN, 8192, 158, False, room, floor_max_tokens=4096)
    said = str(refused.value)
    assert said.startswith("ZERO FALLBACK: KV cache budget too small: "), said
    assert f"{floor} positions need {floor * TOKEN / 1e6:.0f} MB of cache, " in said, said
    assert f"{room / 1e6:.0f} MB left." in said, said
