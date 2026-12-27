"""A vlm flow hands its language model the positions its graph declares, on one line or on three planes
(`shared_steps.VLMSteps._lm_position_rank`; walked in `test_a_sense_is_read_at_places_of_the_prompt.py`), and the
command line asks a request for its prompt alone."""
import pytest

from neurobrix.core.flow.shared_steps import VLMSteps


def test_the_position_form_is_the_rank_the_lm_graph_declares():
    assert VLMSteps._lm_position_rank({"input::position_ids": {"shape": ["B", "S"]}}) == 2
    assert VLMSteps._lm_position_rank({"input::position_ids": {"shape": [3, "B", "S"]}}) == 3


@pytest.mark.parametrize("tensors", [{}, {"input::position_ids": {"shape": ["S"]}},
                                     {"input::position_ids": {"shape": [1, 3, "B", "S"]}}])
def test_a_graph_declaring_neither_form_is_refused_by_name(tensors):
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: the vlm flow feeds the language model its positions"):
        VLMSteps._lm_position_rank(tensors)


def test_the_command_line_asks_a_vlm_request_for_a_text_or_something_to_look_at():
    from argparse import Namespace
    from neurobrix.core.runtime.output_dispatch import validate_required_inputs
    validate_required_inputs("vlm", Namespace(prompt="Write a function.", input_image=None))
    validate_required_inputs("vlm", Namespace(prompt=None, input_image="cat.png"))
    with pytest.raises(RuntimeError, match="requires --prompt or --turns or --input-image or --input-video or --audio or --messages"):
        validate_required_inputs("vlm", Namespace(prompt=None, input_image=None))
