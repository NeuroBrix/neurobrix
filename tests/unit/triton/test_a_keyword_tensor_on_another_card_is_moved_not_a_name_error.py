"""The multi-device loop moves a keyword Tensor that lives on another card, as it moves a positional one. Red on main
320ecaa7f: the walker of the keywords called `needs_move` / `transfer_tensor`, which only the other one imported
(locally), so the first keyword tensor needing a cross-device move raised NameError."""
from nbxtensor import Tensor

from neurobrix.triton.multi_device_align import align_slow_op


def test_a_keyword_tensor_needing_a_move_is_moved():
    t = Tensor.__new__(Tensor)                    # a Tensor as the walker sees it, no device needed
    moved = Tensor.__new__(Tensor)
    target, args, kwargs = align_slow_op(1, (), {"x": t, "n": 3}, needs_move_fn=lambda tensor, dev: tensor is t,
                                         transfer_fn=lambda tensor, dev: moved)
    assert target == 1 and args == () and kwargs == {"x": moved, "n": 3}
