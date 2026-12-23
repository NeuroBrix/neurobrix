"""The derivation derives a VLM's vision tower and projector UNDER THE PROFILE it derives for - its native-bf16 flag and
its attention budget - on the image as the container's creator prepares it, and the decoder over the prompt the flow
writes for it.

The VLM extent sites called `run_at_inputs(..., False, (0, 1, 1), ...)`: no native bf16, a zero attention budget. On a
V100 that is the profile by coincidence; on the Mac's M4 Pro (bf16 native) the vision tower's output was derived fp32
and the projector keyed with a fp32 activation, a key no run asks (2026-10-14). And the image was counted beside the
flow: a preparation, a prompt and a run count of the census's own.

What this test does if the code is wrong: the profile cells fail when a site hands `run_at_inputs` a flag or a budget
other than the profile's; the feed cells when a tower is fed other arrays than the flow feeds it, or the decoder another
length than the flow's prompt; the count cell when a chain whose vectors do not fill the prompt's places is derived.
No card, no model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import derived_census as D  # noqa: E402
from neurobrix.core.module.vision.visual import read_visual  # noqa: E402
from tests.unit.decoder_facts import decoding  # noqa: E402
from tests.unit.flow._vlm_walk import GRAPHS, H, LM, PROJ, VISION  # noqa: E402
from tests.unit.tokenizer_facts import config  # noqa: E402
from tests.unit.vlm_container import CREATORS, MARKS, NAMES, MarkTokenizer, front_end, graph_of  # noqa: E402

SDPA = (123456, 4, 5)


class Census:
    """The sites of a request about a picture over the container of `creator`; `seen` holds what each run of the tower
    and of its projection was handed, (component, inputs, native bf16, attention budget)."""

    def __init__(self, creator, root, monkeypatch, lost=0, kept_of=None, patches=0):
        names, parts, template, order = CREATORS[creator]
        self.container, self.seen, self.decoder = root / "M", [], None
        front_end(self.container, creator)
        tokens = self.container / "modules" / "tokenizer" / "tokenizer_config.json"
        tokens.parent.mkdir(parents=True)
        tokens.write_text(json.dumps(config(boi_token="<i>", eoi_token="</i>")))
        self.picture = root / "picture.png"
        Image.fromarray(np.full((480, 640, 3), 90, np.uint8)).save(self.picture)
        graphs = {name: graph_of({n: (dtype, [H if d == H else d for d in shape]) for n, (dtype, shape) in inputs.items()})
                  for name, inputs in GRAPHS[creator].items()}
        self.visual = read_visual(self.container, "image", str(self.picture))
        runs = [n for g in self.visual.groups for n in g.runs] if len(self.visual.passes) > 1 else [self.visual.count]
        fed = {VISION: 0, PROJ: 0}

        def run_at_inputs(_model, comp, dtype, mode, inputs, has_native_bf16, sdpa, _unhandled, **_kw):
            self.seen.append((comp, inputs, has_native_bf16, tuple(sdpa)))
            count = kept_of if kept_of and comp == VISION else runs[fed[comp]] - lost
            fed[comp] += 1
            return [], D.Outputs({f"output_{i}": [1, count + (0 if i else patches), H] for i in range(3)}, ["output_0"] if kept_of else [])
        self.projects = PROJ in graphs
        graphs["head"] = graph_of({"hidden": ("float32", [1, 1, H])})
        self.topology = decoding("vlm", LM, head="head", components=[c for c in (VISION, PROJ) if c in graphs], vlm={
            "vision_component": VISION, "vision_projection_component": PROJ if self.projects else None, "prompt_order": order})
        self.defaults = {"max_tokens": 8, "prompt_template": template, "lm_config": {f"{n}_token_id": NAMES[n] for n in names}}
        self.plan = {"components": [{"name": name, "dtype": "bfloat16"} for name in graphs]}
        monkeypatch.setattr(D, "CACHE", root)
        monkeypatch.setattr(D, "raw_graph", lambda _model, comp: graphs[comp])
        monkeypatch.setattr(D, "run_at_inputs", run_at_inputs)
        self.tokenizer = MarkTokenizer(MARKS, parts)
        monkeypatch.setattr(D, "container_tokenizer", lambda _model: self.tokenizer)
        monkeypatch.setattr(D, "_decoder_sites", self._decodes)

    def _decodes(self, _model, lm, _plan, first, most, feed, batch=1):
        self.decoder = (lm, first, most, feed(first))
        return []

    def sites(self, **profile):
        return D.extent_sites("M", self.topology, self.defaults, self.plan, "say", None, None, str(self.picture), **profile)


ALL = pytest.mark.parametrize("creator", sorted(CREATORS))


@ALL
@pytest.mark.parametrize("native,sdpa", [(True, SDPA), (False, (7, 1, 1))])
def test_the_tower_and_the_projection_are_derived_under_the_profile(creator, native, sdpa, tmp_path, monkeypatch):
    census = Census(creator, tmp_path, monkeypatch)
    census.sites(has_native_bf16=native, sdpa=sdpa)
    chain = [VISION, PROJ] if census.projects else [VISION]
    assert [run[0] for run in census.seen] == chain * len(census.visual.passes)
    assert {run[2:] for run in census.seen} == {(native, sdpa)}


@ALL
def test_the_tower_is_fed_the_picture_the_flow_feeds_it(creator, tmp_path, monkeypatch):
    census = Census(creator, tmp_path, monkeypatch)
    ((label, _, _, steps), (head, *_)) = census.sites()
    assert (label, head) == ("vision tower and projection" if census.projects else "vision tower", "head last position")
    for inputs in (inputs for comp, inputs, *_ in census.seen if comp == PROJ):         # as many axes as its graph declares
        assert {name: np.ndim(np.empty(one) if isinstance(one, list) else one) for name, one in inputs.items()} == {
            name: len(shape) for name, (_, shape) in GRAPHS[creator][PROJ].items()}
    towers = [inputs for comp, inputs, *_ in census.seen if comp == VISION]
    declared = GRAPHS[creator][VISION]
    for inputs, one in zip(towers, census.visual.passes):
        assert set(inputs) == set(declared)
        for name, (dtype, _) in declared.items():
            if dtype.startswith("float"):
                assert inputs[name] == list(one.pixels.shape)
            else:
                assert np.array_equal(inputs[name], one.mask if dtype == "bool" else one.places) and inputs[name].dtype == dtype
    assert [comp for comp, _ in steps(1)] == [run[0] for run in census.seen]


@ALL
def test_the_decoder_is_derived_over_the_prompt_the_flow_writes(creator, tmp_path, monkeypatch):
    census = Census(creator, tmp_path, monkeypatch)
    census.sites()
    lm, first, most, inputs = census.decoder
    written = len(census.tokenizer.encode("".join(["say"]), padding=False, add_special_tokens=False))
    assert (lm, most) == (LM, 8)
    assert census.visual.count + written < first <= census.visual.positions + written + 16
    assert set(inputs) == set(GRAPHS[creator][LM])
    assert inputs["inputs_embeds"] == [1, first, H] and inputs["position_ids"][-1] == first
    for name in {"position_ids", "visual_pos_masks"} & set(inputs):
        assert len(inputs[name]) == len(GRAPHS[creator][LM][name][1])


@pytest.mark.parametrize("creator", ["gemma", "glm"])
def test_a_tower_that_learns_how_many_rows_it_keeps_gives_the_picture_s_places(creator, tmp_path, monkeypatch):
    """Its graph declares the most it may keep; the preparation of the picture counts what it does keep."""
    census = Census(creator, tmp_path, monkeypatch, kept_of=5000)
    census.sites()
    if census.projects:
        fed = next(inputs for comp, inputs, *_ in census.seen if comp == PROJ)
        assert any(census.visual.count in shape for shape in fed.values() if isinstance(shape, list))
    assert census.decoder[1] > census.visual.count
    (tmp_path / "less").mkdir()
    with pytest.raises(SystemExit, match="keeps at most 2 vectors a pass"):
        Census(creator, tmp_path / "less", monkeypatch, kept_of=2).sites()


def test_a_chain_that_does_not_fill_the_places_is_refused(tmp_path, monkeypatch):
    census = Census("glm", tmp_path, monkeypatch, lost=1)
    with pytest.raises(SystemExit, match="vectors for the"):
        census.sites()


def test_a_tower_that_gives_its_patches_first_is_counted_by_the_merged_ones(tmp_path, monkeypatch):
    census = Census("glm", tmp_path, monkeypatch, patches=100)
    assert not census.projects
    census.sites()
    assert census.decoder[1] > census.visual.count


def test_a_request_runs_its_tower_its_projection_its_decoder_and_its_head(tmp_path, monkeypatch):
    assert D.vlm_runs("M", Census("gemma", tmp_path, monkeypatch).topology) == {VISION, PROJ, LM, "head"}
    (tmp_path / "bare").mkdir()
    assert D.vlm_runs("M", Census("glm", tmp_path / "bare", monkeypatch).topology) == {VISION, LM, "head"}


def test_places_that_do_not_share_out_among_the_passes_are_refused(tmp_path, monkeypatch):
    census = Census("gemma", tmp_path, monkeypatch, kept_of=5000)
    (one,) = census.visual.passes
    two = census.visual._replace(passes=(one, one), groups=(census.visual.groups[0]._replace(runs=(5,)),))
    assert two.count == 5
    with pytest.raises(SystemExit, match="2 pass.es. are to fill the 5 places"):
        D._visual_steps("M", census.topology, census.plan, two)


@pytest.mark.parametrize("rows,width,why", [
    ((4, 4), 8, None), ((9, 4), 9, None), ((9, 6), None, "gives 9 vectors"), ((9,), None, "gives 9 vectors")],
    ids=["its first output", "its merged ones", "neither", "one output"])
def test_the_vectors_of_a_tower_are_its_first_output_that_fills_the_places(rows, width, why, tmp_path, monkeypatch):
    census = Census("glm", tmp_path, monkeypatch)
    seen = census.visual._replace(groups=(census.visual.groups[0]._replace(runs=(4,)),))
    monkeypatch.setattr(D, "run_at_inputs", lambda *a, **k: ([], D.Outputs(
        {f"output_{i}": [n, 8 + i] for i, n in enumerate(rows)}, [])))
    if why:
        with pytest.raises(SystemExit, match=why):
            D._visual_steps("M", census.topology, census.plan, seen)
    else:
        assert D._visual_steps("M", census.topology, census.plan, seen)[1] == (4, width)
