"""A video a request asks about: read at the rate the request names, under the variable the container names; refused by
name by a model that answers about none. An image with no size made of whole tokens is refused, as its creator does."""
import pytest

from neurobrix.core.module.vision import input_processor, visual


def test_the_video_is_read_at_its_rate_under_the_variable_the_container_names(monkeypatch, tmp_path):
    monkeypatch.setattr(input_processor, "read_visual", lambda *asked: asked)
    topology = {"flow": {"vlm": {"image_variable": "global.pixels"}}}
    assert input_processor.prepare_video_inputs(topology, "m", "clip.mp4", tmp_path, 3.0) == {
        "global.pixels": (tmp_path, "video", "clip.mp4", 3.0)}


def test_a_model_that_answers_about_no_video_refuses_it_by_name(monkeypatch, tmp_path):
    monkeypatch.setattr(input_processor, "read_visual", lambda *asked: asked)
    with pytest.raises(RuntimeError, match="some-model answers about no video"):
        input_processor.prepare_video_inputs({"flow": {}}, "some-model", "clip.mp4", tmp_path)


def test_an_image_with_no_size_of_whole_tokens_is_refused():
    facts = {"pooling_kernel_size": 3, "patch_size": 16, "max_soft_tokens": 1}
    assert visual._pooled_size(100, 100, facts) == (48, 48)
    assert visual._pooled_size(100, 900, {**facts, "max_soft_tokens": 4}) == (48, 192)
    with pytest.raises(RuntimeError, match="300 x 301 pixels has no size of whole tokens"):
        visual._pooled_size(300, 301, {**facts, "max_soft_tokens": 0.5})
