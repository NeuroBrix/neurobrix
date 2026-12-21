"""`GET /v1/capabilities` carries the served model's `specialties`, read from its container manifest by the
one core reader (`[]` when the manifest declares none). Device-free, through the route itself, in the fake
door style of test_http_capability_parity.py.

What it would do if the code were wrong: the key dropped from the route (red: KeyError); the list read from
somewhere other than the served package's manifest (red on the declared case)."""
from tests.unit.serving.test_http_capability_parity import _fake_door

from neurobrix.serving.openai_api import routes


def test_the_route_carries_the_declared_specialties(tmp_path):
    door, _, _ = _fake_door(tmp_path, family="llm", manifest={
        "family": "llm", "model_name": "org/prover", "specialties": ["formal-math", "reasoning"]})
    rec = routes.capabilities(door)
    assert rec["model"] == "org/prover" and rec["specialties"] == ["formal-math", "reasoning"]


def test_a_manifest_without_the_key_gives_an_empty_list(tmp_path):
    door, _, _ = _fake_door(tmp_path, family="llm")
    assert routes.capabilities(door)["specialties"] == []


def test_before_the_engine_holds_a_package_the_daemon_s_package_is_read(tmp_path):
    door, _, _ = _fake_door(tmp_path, family="image", manifest={
        "family": "image", "model_name": "org/painter", "specialties": ["text-to-image"]})
    door.daemon._engine.package = None
    door.daemon._engine.capabilities = lambda: {}
    assert routes.capabilities(door)["specialties"] == ["text-to-image"]
