"""A voice that reads phonemes holds two networks that name the words of a text, and a request runs one: the plan is solved
without the other, which runs nothing, on both branches.

Red if the network set aside is refused as one without a graph: every request to Kokoro-82M was."""
import json

import pytest

from neurobrix import branch_door
from neurobrix.nbx import NBXContainer
from tests.unit.prism._pinned_machine import V100_32GB, pin_dedicated_card, pin_host, pin_no_calibration, profile
from tests.unit.tiling.test_a_vendor_s_tile_runs_its_video_convolutions_in_chunks import _convolution

FRONT = {"brick": "misaki", "tagger": "words", "transformer_tagger": "words_transformer"}


@pytest.mark.parametrize("engine", ["compiled", "triton"])
@pytest.mark.parametrize("inputs, aside", [(frozenset(), "words_transformer"), (frozenset({"transformer_tagger"}), "words")])
def test_the_plan_is_solved_without_it(tmp_path, monkeypatch, engine, inputs, aside):
    if engine == "compiled":
        pytest.importorskip("torch")
    pin_dedicated_card(monkeypatch, 32501, 306, "a 32 GB V100")
    pin_host(monkeypatch, 257530, 200000, "its host")
    pin_no_calibration(monkeypatch)
    monkeypatch.setattr(branch_door, "_CHOSEN", ["triton" if engine == "triton" else "pytorch"])
    root = tmp_path / "Synth-Voice"
    root.mkdir()
    for name in ("words", "words_transformer"):
        (root / "components" / name).mkdir(parents=True)
        for member, held in (("graph.json", _convolution(4)), ("profile.json", {"config": {"creator_dtype": "float16"}}), ("runtime.json", {}), ("neurotax_map.json", {}),
                             ("weights_index.json", {"tensors": {}})):
            (root / "components" / name / member).write_text(json.dumps(held))
    (root / "runtime").mkdir(exist_ok=True)
    neural = {"type": "auxiliary", "backbone": "transformers", "blocks": 0, "globals": 1}
    for path, held in (("manifest.json", {"nbx_container_version": "0.2", "model_name": "Synth-Voice", "family": "tts", "dtype": "float16",
                                          "components": dict.fromkeys(("words", "words_transformer"), neural)}),
                       ("topology.json", {"components": {"words": {}, "words_transformer": {}}, "connections": [],
                                          "flow": {"type": "audio", "order": [], "audio": {"stages": []}, "text_front_end": FRONT}}),
                       ("runtime/variables.json", {}), ("runtime/defaults.json", {})):
        (root / path).write_text(json.dumps(held))
    config, solver = branch_door.names("prism", "", "InputConfig")[0], branch_door.names("prism", "", "PrismSolver")[0]()
    asked = config(batch_size=1, height=112, width=176, num_frames=1, vae_scale=8, temporal_compression=1, mode="audio", inputs=inputs)
    plan = solver.solve_smart(NBXContainer.load(str(root)), profile(V100_32GB), asked, mode=engine)
    held = plan.component_memory
    assert held[aside].activation_bytes == 0 < held[({"words", "words_transformer"} - {aside}).pop()].activation_bytes
