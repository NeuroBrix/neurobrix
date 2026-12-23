"""Between a plan that computes everything on the card and one that computes a component on the host, a time decides only
when both have one. Without it the card is taken: Sana 4K on a V100-32GB sent its VAE to the processor, 206 s, because
the streamed plan (62 s) had no reload rate to be timed with, and nothing said so."""
import importlib
from pathlib import Path

import pytest
import yaml

import neurobrix

BRANCHES = pytest.mark.parametrize("branch", ["pytorch", "triton"])
CARD, HOST = {"dit": "cuda:0", "vae": "cuda:0"}, {"dit": "cuda:0", "vae": "cpu"}
WHY = "no reload rate"


def _names(branch, candidates, estimates):
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    for name in {c[1] for c in candidates}:
        assert solver.STRATEGY_RANK[name] == solver.STRATEGY_RANK[candidates[0][1]], "the cells compare within one rank"
    return [c[1] for c in solver.order_candidates(candidates, estimates)]


def _pair(branch):
    """Two strategies of one rank, the first streamed on the card."""
    ranks = importlib.import_module(f"neurobrix.{branch}.prism.solver").STRATEGY_RANK
    return "layer_streaming", next(n for n, r in ranks.items() if r == ranks["layer_streaming"] and n != "layer_streaming")


@BRANCHES
@pytest.mark.parametrize("card_s,host_s,card_first", [
    (WHY, 206.0, True), (WHY, WHY, True), (62.0, 206.0, True), (300.0, 206.0, False), (62.0, WHY, True)])
def test_the_host_goes_after_the_card_unless_both_times_say_otherwise(branch, card_s, host_s, card_first):
    streamed, other = _pair(branch)
    for scores in ((300.0, 500.0), (500.0, 300.0)):
        order = _names(branch, [(scores[0], streamed, CARD), (scores[1], other, HOST)], {streamed: card_s, other: host_s})
        assert order == ([streamed, other] if card_first else [other, streamed])


@BRANCHES
def test_two_plans_on_the_card_are_ordered_as_before(branch):
    streamed, other = _pair(branch)
    assert _names(branch, [(500.0, streamed, CARD), (300.0, other, CARD)], {streamed: WHY, other: 9.0}) == [other, streamed]
    assert _names(branch, [(500.0, streamed, HOST), (300.0, other, HOST)], {streamed: WHY, other: 9.0}) == [other, streamed]


@BRANCHES
def test_a_plan_on_the_host_without_a_time_leaves_the_others_to_theirs(branch):
    ranks = importlib.import_module(f"neurobrix.{branch}.prism.solver").STRATEGY_RANK
    card, host, untimed = [n for n, r in ranks.items() if r == ranks["layer_streaming"]][:3]
    asked = [(500.0, card, CARD), (400.0, host, HOST), (300.0, untimed, HOST)]
    assert _names(branch, asked, {card: 300.0, host: 206.0, untimed: WHY}) == [host, card, untimed]


@BRANCHES
@pytest.mark.parametrize("seconds,line", [(3.0, "estimated       3 s  (layer_streaming=?  zero3=3s)"),
                                          (None, "estimated       not estimated  (layer_streaming=?  zero3=3s)")])
def test_the_plan_says_its_own_time_and_each_candidate_s(branch, seconds, line):
    said_of_the_times = importlib.import_module(f"neurobrix.{branch}.prism.time_estimate").said_of_the_times
    assert said_of_the_times(seconds, {"layer_streaming": WHY, "zero3": 3.0})[0] == line


@BRANCHES
def test_the_plan_says_which_fact_a_candidate_s_time_misses(branch):
    solver = importlib.import_module(f"neurobrix.{branch}.prism.solver")
    plan = solver.ExecutionPlan({}, "float16", 0.0, "zero3", {}, estimated_s=3.0, time_estimates={
        "layer_streaming": "not estimated: weight_reload_gbps", "zero3": 3.0})
    said = [line for line in solver.explain_plan(plan).splitlines() if line.startswith("no time")]
    assert said == ["no time         layer_streaming: not estimated: weight_reload_gbps"]


@pytest.mark.parametrize("name", ["v100-16g", "v100-32g", "c4140-4xv100-custom-nvlink"])
def test_the_v100_profiles_state_the_rate_a_streamed_plan_is_timed_with(name):
    held = yaml.safe_load((Path(neurobrix.__file__).parent / "config" / "hardware" / f"{name}.yml").read_text())
    rates = held["host_measured"]["weight_reload_gbps"]
    for engine in ("compiled", "triton"):
        assert set(rates[engine]) == {"BF16", "F16", "F32"} and all(v > 0 for v in rates[engine].values())
