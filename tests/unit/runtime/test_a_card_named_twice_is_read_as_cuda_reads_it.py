"""A device mask that names one card twice, or mixes the two forms, is read as the CUDA runtime reads it — measured, not
guessed (CodeRabbit review 6172033297 on #44; nbxq 1597 follow-up, ORCH 03/12 17:54).

Measured on the Dell (Tesla V100-SXM2, driver 535.309.01, torch.cuda.device_count() in a fresh process per mask,
cardq job 1597-cuda-mask, 03/12/2026 17:53), card 0 = GPU-369eee83-..., another board = GPU-cac23197-...:

    0                       -> 1        GPU-369e (unique prefix)       -> 1
    0,0                     -> 0        GPU-369e...,GPU-369e...        -> 0   a card named twice: no device at all
    0,GPU-369e...           -> 1        GPU-369e...,0                  -> 1   the list ends where the form changes
    0,GPU-cac2... (board 1) -> 1                                              ... even for another, existing card
    0,GPU-ffff... (unknown) -> 1        GPU-ffff...,0                  -> 0   the list ends at an unknown entry
    "" (empty)              -> 0

Before this, `visible_devices` counted `0,GPU-<uuid of 0>` as two devices (one card, twice) and kept both cards of a
mixed mask: setup and the plan would count cards the process does not have. One rule (core/runtime/device_visibility)
for setup's probe and both Prism twins."""
import pytest

from neurobrix.core.runtime.device_visibility import visible_devices

CARDS = {0: ("GPU-369eee83-76ac-c81e-1d5d-cb9b6c488d0f",),
         1: ("GPU-cac23197-88fe-b504-92da-ef0b3b203411", "MIG-dddd0000-1111-2222-3333-444444444444",
             "MIG-eeee0000-1111-2222-3333-444444444444")}
U0, U1 = CARDS[0][0], CARDS[1][0]
UNKNOWN = "GPU-ffffffff-0000-0000-0000-000000000000"


@pytest.mark.parametrize("mask,seen", [
    (["0"], [0]),
    (["0", "0"], []),                       # a card named twice: CUDA sees no device at all
    ([U0, U0], []),
    ([U0, U0[:12]], []),                    # the same card twice, by its UUID and a prefix of it
    (["0", U0], [0]),                       # the list ends where the form changes: card 0 once, never twice
    ([U0, "0"], [0]),
    (["0", U1], [0]),                       # ... even when the other form names another, existing card
    ([U0[:12]], [0]),                       # a unique prefix
    (["0", UNKNOWN], [0]),                  # the list ends at an unknown entry
    ([UNKNOWN, "0"], []),
    ([], []),
    (["1", "0"], [1, 0]),                   # distinct cards in one form, in the mask's order
    ([U1, U0], [1, 0]),
])
def test_a_mask_is_read_as_the_cuda_runtime_reads_it(mask, seen):
    assert visible_devices(mask, CARDS) == seen


def test_two_mig_instances_of_one_board_are_two_devices_and_one_named_twice_is_none():
    m1, m2 = CARDS[1][1], CARDS[1][2]
    assert visible_devices([m1, m2], CARDS) == [1, 1]          # two instances: two devices on that board
    assert visible_devices([m1, m1], CARDS) == []              # one instance named twice: none, as a card twice
