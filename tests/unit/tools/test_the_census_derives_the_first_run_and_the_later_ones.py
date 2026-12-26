"""A float16 model runs at two precisions (`core/runtime/precision_contract`): its first run has no record of its ranges and
stores its products in fp32, the later ones read the record that run wrote and store them in fp16. And every decode step ends
with a draw no graph holds (`triton/samplers.sample_next_id`). `tools/derived_census` derives the keys of all three."""
import functools
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

import derived_census as DC  # noqa: E402
from tests.unit.workshop_configuration import the_workshop_configuration  # noqa: E402
with the_workshop_configuration():
    import certified_census as CC  # noqa: E402

from neurobrix.core.config.container_contract import ContractRefusal  # noqa: E402
from neurobrix.core.runtime.precision_contract import FLAG_ENV  # noqa: E402
from neurobrix.kernels import census_table as T  # noqa: E402
from tests.unit.kernels._vendor_file import bind_vendor_file  # noqa: E402
from tests.unit.runtime.test_an_option_the_model_does_not_read_is_ignored import LLM, _container  # noqa: E402


def _said(dtype, seen):
    """A derivation that keys the precision it is made at, and holds what a run at the other one would have built."""
    def derive(model, hw, mode, rung, req):
        state = os.environ.get(FLAG_ENV)
        seen.append((state, dict(DC._CONTRACTS), dict(DC._SEQUENCE_GRAPHS)))
        DC._CONTRACTS["x"] = DC._SEQUENCE_GRAPHS["x"] = state
        DC.SESSION_CHUNKS[mode] = f"chunks {state}"
        return {("op", "matmul", state)}, {"components": [{"dtype": "float32"}, {"dtype": dtype}], "at": state}, None, {f"NOTE {state}": 2, "NOTE both": 1}
    return derive


@pytest.mark.parametrize("dtype,states", [("float16", ["0", "1"]), ("torch.float16", ["0", "1"]), ("float32", ["0"]), ("bfloat16", ["0"])])
@pytest.mark.parametrize("kept", [None, "1"])
def test_a_model_that_measures_its_ranges_is_derived_before_and_after(monkeypatch, dtype, states, kept):
    monkeypatch.delenv(FLAG_ENV, raising=False) if kept is None else monkeypatch.setenv(FLAG_ENV, kept)
    seen = []
    monkeypatch.setattr(DC, "derive_keys", _said(dtype, seen))
    monkeypatch.setattr(DC, "plan_record", lambda *a: {"components": [{"dtype": dtype}], "at": os.environ.get(FLAG_ENV)})
    kind, (derived, unhandled, chunks), inputs = DC._derive_job(("m", "hw", "triton", 1, []))
    assert kind == "ok" and seen == [(state, {}, {}) for state in states], "each precision builds its own contracts and graphs"
    assert sorted(derived) == [("op", "matmul", state) for state in states]
    assert unhandled == {**{f"NOTE {state}": 2 for state in states}, "NOTE both": 1}
    assert chunks == f"chunks {states[-1]}", "a session is priced as the runs that follow the first"
    assert len(set(inputs["plan"].split("+"))) == len(states)
    assert len(DC._plan_job(("m", "hw", "triton", 1, [])).split("+")) == len(states)
    assert os.environ.get(FLAG_ENV) == kept


@pytest.mark.parametrize("flow", ["autoregressive_generation", "vlm", "audio_llm"])
def test_the_draw_is_keyed_at_the_vocabulary_and_at_every_number_of_candidates(flow):
    with bind_vendor_file("7.0"):
        keys = {(kernel, key) for _uid, kernel, key in DC.drawn_from({"flow": {"type": flow}}, {"lm_config": {"vocab_size": 156940}}, "m")}
    rows = {key[1] for _kernel, key in keys}
    assert rows == {1 << k for k in range(19)}
    assert ("softmax.forward_looped", (8, 262144, False, "fp32", "fp32")) in keys and ("softmax.forward", (8, 64, False, "fp32", "fp32")) in keys
    assert len(keys) == 19


def test_a_flow_that_draws_otherwise_has_no_such_key_and_a_vocabulary_not_said_is_refused():
    assert DC.drawn_from({"flow": {"type": "iterative_process"}}, {}, "m") == [] == DC.drawn_from({}, {}, "m")
    with pytest.raises(ContractRefusal, match="vocab_size"):
        DC.drawn_from({"flow": {"type": "vlm"}}, {"lm_config": {}}, "m")


def test_the_commands_of_a_campaign_are_of_the_models_it_names(tmp_path, monkeypatch):
    (tmp_path / "asked.json").write_text(json.dumps({"other": [["--prompt", "x"]]}))
    monkeypatch.setattr(DC, "CACHE", tmp_path)
    (tmp_path / "m").mkdir()
    (tmp_path / "m/manifest.json").write_text("{}")
    with pytest.raises(SystemExit, match="other not among --models"):
        DC.main(["table", "--models", "m", "--hardware", "v100-16g", "--rungs", "4096", "--table", "nvidia/x", "--logs", str(tmp_path), "--requests", str(tmp_path / "asked.json")])


def test_each_command_of_a_campaign_is_derived_after_the_models_own(tmp_path, monkeypatch):
    (tmp_path / "asked.json").write_text(json.dumps({"m": [["--prompt", "of the campaign"], ["--prompt", "and another"]]}))
    monkeypatch.setattr(DC, "CACHE", tmp_path)
    (tmp_path / "m").mkdir()
    (tmp_path / "m/manifest.json").write_text("{}")
    asked = tmp_path / "derived"
    for name, value in (("_family", lambda m: "llm"), ("_tiling_probe", lambda *a: None), ("_graph_sha", lambda m: "c0ffee"),
                        ("census_requests", lambda *a: [["--prompt", "its own"]])):
        monkeypatch.setattr(CC, name, value)
    monkeypatch.setattr(T, "table_path", lambda *a: tmp_path / "16g.jsonl")

    def derive(model, hw, mode, rung, request):
        with open(asked, "a") as f:
            f.write(request[1] + "\n")
        return set(), {"components": []}, None, {}
    monkeypatch.setattr(DC, "derive_keys", derive)
    monkeypatch.setattr(DC, "_derive_jobs", functools.partial(DC._derive_jobs, start_method="fork"))    # a spawned worker (macOS) reads the tool anew, without `derive`
    DC.main(["table", "--models", "m", "--hardware", "v100-16g", "--rungs", "4096", "--modes", "triton", "--table", "nvidia/x",
             "--logs", str(tmp_path / "logs"), "--requests", str(tmp_path / "asked.json")])
    assert sorted(asked.read_text().splitlines()) == ["and another", "its own", "of the campaign"]


def test_the_draw_is_among_the_launches_of_a_request(monkeypatch):
    monkeypatch.setattr(DC, "extent_sites", lambda *a: [])
    with bind_vendor_file("7.0"):
        found = DC.derive_extents("m", "triton", {"flow": {"type": "vlm"}}, {"lm_config": {"vocab_size": 5}}, {"components": []}, True, (0, 0, 0), {})
    assert {key[1] for _uid, _kernel, key in found} == {1, 2, 4, 8}


def test_a_command_is_derived_as_the_run_settles_it(tmp_path, monkeypatch):
    """An option this model does not read is set aside; a prompt it needs may be left out, the census keys every length."""
    monkeypatch.setattr(DC, "CACHE", tmp_path)
    model = _container(tmp_path / "m", "llm", LLM)
    manifest = json.loads((tmp_path / "m/manifest.json").read_text())
    args = DC.settled_args("m", manifest, ["--seed", "3", "--speaker", "tara"], "triton", "v100-16g")
    assert model.family == "llm" and (args.seed, args.speaker, args.prompt) == (3, None, None)
