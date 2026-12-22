"""Which image conditions a generation, and the Triton zero3 budget of what is not a block."""
from neurobrix.core.module.vision.input_processor import is_conditioning_image
from neurobrix.triton.strategies.zero3 import Zero3Strategy


def test_the_image_of_a_model_that_answers_about_it_conditions_nothing(tmp_path):
    assert is_conditioning_image({"flow": {"vlm": {"image_variable": "global.image"}}}, tmp_path) is False
    assert is_conditioning_image({"flow": {"type": "iterative_process"}}, tmp_path) is True


def test_triton_zero3_resident_blocks_counts_extra_on_card_bytes():
    class _FakeTensor:
        def __init__(self, nbytes, kind="cpu"):
            self._nbytes = nbytes
            self.device = type("D", (), {"kind": kind})()

        def nbytes(self):
            return self._nbytes

    real_blocks = {
        0: {"weight_tensor_ids": ["b0"]},
        1: {"weight_tensor_ids": ["b1"]},
        2: {"weight_tensor_ids": ["b2"]},
    }
    cpu_originals = {
        "b0": _FakeTensor(100),
        "b1": _FakeTensor(100),
        "b2": _FakeTensor(100),
    }
    res, spent = Zero3Strategy._resident_blocks(None, real_blocks, cpu_originals, budget=250, extra_on_card=120)
    assert res == {0}
    assert spent == 220
