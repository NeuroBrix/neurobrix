"""Three requests of one text on a flow that stays loaded, the second with another image and another sound: the places a
prompt keeps for a medium have the same ids whatever the medium is, so nothing one request decoded may serve another."""
import pytest

from tests.unit.flow._component_dtypes import SIDES, Side
from tests.unit.flow._vlm_walk import AUDIO, VISION, Walk

A, END = 1097, 1


@SIDES
@pytest.mark.parametrize("creator", ["glm", "qwen3_omni", "gemma", "minicpm", "ming"])
def test_each_request_reads_its_whole_prompt_with_its_own_vectors(side, creator, tmp_path, monkeypatch):
    sound = creator in ("gemma", "ming")
    walk = Walk(Side(side, monkeypatch), tmp_path, monkeypatch, creator, [("image", [4])], sound)
    walk.counts = {VISION: walk.counts[VISION] * 3, AUDIO: walk.counts[AUDIO] * 3}
    asked, first = dict(walk.resolved), []
    for _ in range(3):
        walk.resolved.clear()
        walk.resolved.update(asked)
        walk.steps = []
        walk.decode(monkeypatch, [A, END])
        first.append(walk.steps[0])
    for k, (text, positions) in enumerate(first):
        assert positions == first[0][1], "a prompt read from its first row"
        assert all(f"v{4 * k + i}" in text for i in range(4)), "the vectors of its own image"
        assert text != first[(k + 1) % 3][0]
    assert len(walk.spans) == 3, "a cache of its own for each request"
