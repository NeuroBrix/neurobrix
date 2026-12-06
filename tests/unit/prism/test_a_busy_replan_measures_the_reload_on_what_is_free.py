"""A busy re-plan measures the reload rate on the memory free NOW, never on the card's declared size (the owner: no
card is ever refused, slow is acceptable). Before: the probe chose the asked model's smallest component under the
DECLARED card (a 16 GB V100), loaded Sana's 4.9 GB text encoder on a card another process held 11.9 GB of, ran out of
memory in its child, and the busy machine was refused ("no plan fits it either") instead of re-planned.

What each test would do if the code were wrong, in both Prism twins:
(a) a busy re-plan probes the asked model's 3 GB component on a card with 2 600 MB free, not the 1 GB one of the
    cache that fits (red);
    an idle card no longer probes what it probes today (red);
(b) an installation's staging tree beside the cached models (an empty weights index while it extracts) stops the
    measure, or is probed, instead of being passed over as every cache discovery passes it over (red);
(c) an out-of-memory probe stops the launch instead of handing the probe to the next smaller component (red); when
    no component fits, the measure raises instead of leaving the rate unmeasured (red)."""
from __future__ import annotations

import importlib
import json

import pytest
import yaml

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

TWINS = ("pytorch", "triton")
GB = 1 << 30


def _component(root, name, size):
    c = root / "components" / name
    c.mkdir(parents=True)
    (c / "weights_index.json").write_text(json.dumps({"tensors": {"w": {"dtype": "bfloat16", "size_bytes": 1}}}))
    with open(c / "w.safetensors", "wb") as f:
        f.truncate(size)                    # sparse: the size is what the probe reads


@pytest.fixture(params=TWINS)
def machine(request, tmp_path, monkeypatch):
    """A generated profile of a 16 GB card owing its BF16 reload rate; the asked model (`Asked`) whose smallest BF16
    component is 3 GB, and another model of the cache (`Other`) holding a 2.5 GB and a 1 GB BF16 component."""
    A = importlib.import_module(f"neurobrix.{request.param}.prism.autodetect")
    OF = importlib.import_module(f"neurobrix.{request.param}.prism.owed_facts")
    AP = importlib.import_module(f"neurobrix.{request.param}.prism.arena_probe")
    import neurobrix.core.paths as paths
    monkeypatch.setattr(A, "HARDWARE_DIR", tmp_path)
    cache = tmp_path / "cache"
    _component(cache / "Asked", "text_encoder", 3 * GB)
    _component(cache / "Asked", "transformer", 7 * GB)
    _component(cache / "Other", "lm", 5 * GB // 2)
    _component(cache / "Other", "head", 1 * GB)
    monkeypatch.setattr(paths, "cache_dir", lambda: cache)
    (tmp_path / "default-abc.yml").write_text(yaml.safe_dump({
        "id": "default-abc", "cpu": {"model": "x"},
        "devices": [{"brand": "nvidia", "model": "Tesla V100-SXM2-16GB", "memory_mb": 16384}]}))
    return OF, AP, cache / "Asked"


def _card(monkeypatch, AP, free_bytes):
    """The probe's child on a card with `free_bytes` free: a component that does not fit dies out of memory."""
    probed = []

    def child(root, comp, hw, engine):
        from pathlib import Path
        size = sum(f.stat().st_size for f in (Path(root) / "components" / comp).rglob("*.safetensors"))
        probed.append((Path(root).name, comp))
        if size > free_bytes:
            raise AP.ProbeOutOfMemory(f"the arena probe of {Path(root).name}:{comp} x{engine} failed: out of memory")
        return {"container": Path(root).name, "component": comp, "draws": []}
    monkeypatch.setattr(AP, "child", child)
    return probed


def test_a_busy_replan_probes_the_component_that_fits_what_is_free(machine, monkeypatch):
    OF, AP, asked = machine
    probed = _card(monkeypatch, AP, 2600 << 20)
    assert OF.measure_reload_rates("default-abc", "compiled", asked, free_mb=2600.0) == ["BF16"]
    assert probed == [("Other", "head")], "the cache's smallest that fits what is free, never the 3 GB one"


def test_an_idle_card_probes_what_it_probes_today(machine, monkeypatch):
    OF, AP, asked = machine
    probed = _card(monkeypatch, AP, 16 * GB)
    assert OF.measure_reload_rates("default-abc", "compiled", asked) == ["BF16"]
    assert probed == [("Asked", "text_encoder")], "idle: the asked model's own smallest component, as before"


def test_the_free_memory_never_raises_the_bound_above_the_declared_card(machine, monkeypatch):
    OF, AP, asked = machine
    probed = _card(monkeypatch, AP, 64 * GB)
    assert OF.measure_reload_rates("default-abc", "compiled", asked, free_mb=64 * 1024.0) == ["BF16"]
    assert probed == [("Asked", "text_encoder")]


def test_an_out_of_memory_probe_hands_over_to_the_next_smaller_component(machine, monkeypatch):
    """The reading said 3 972 MB, the card holds 2 GB by the time the child loads: the asked model's 3 GB and the
    cache's 2.5 GB die out of memory, the 1 GB one is measured."""
    OF, AP, asked = machine
    probed = _card(monkeypatch, AP, 2 * GB)
    assert OF.measure_reload_rates("default-abc", "compiled", asked, free_mb=3972.0) == ["BF16"]
    assert probed == [("Asked", "text_encoder"), ("Other", "lm"), ("Other", "head")]


def test_no_component_fits_leaves_the_rate_unmeasured_and_raises_nothing(machine, monkeypatch):
    OF, AP, asked = machine
    probed = _card(monkeypatch, AP, 512 << 20)
    assert OF.measure_reload_rates("default-abc", "compiled", asked, free_mb=3972.0) == []
    assert probed == [("Asked", "text_encoder"), ("Other", "lm"), ("Other", "head")]



def _staging(cache, name):
    """`<name>.installing.<host>.<pid>`: a model mid-extraction, its weights index not yet written (empty)."""
    c = cache / f"{name}.installing.thehost.4242" / "components" / "head"
    c.mkdir(parents=True)
    (c / "weights_index.json").write_text("")
    with open(c / "w.safetensors", "wb") as f:
        f.truncate(1 * GB)
    return c


def test_an_installation_in_progress_is_never_read_or_probed(machine, monkeypatch):
    OF, AP, asked = machine
    _staging(asked.parent, "Third")
    probed = _card(monkeypatch, AP, 16 * GB)
    assert OF.measure_reload_rates("default-abc", "compiled", asked) == ["BF16"]
    assert probed == [("Asked", "text_encoder")]


def test_a_staging_tree_never_stands_in_on_a_busy_card(machine, monkeypatch):
    OF, AP, asked = machine
    c = _staging(asked.parent, "Third")
    (c / "weights_index.json").write_text(json.dumps({"tensors": {"w": {"dtype": "bfloat16", "size_bytes": 1}}}))
    _component(asked.parent / "Other.replaced.thehost.4242.1700000000", "tiny", 1 * GB // 2)
    probed = _card(monkeypatch, AP, 2 * GB)
    assert OF.measure_reload_rates("default-abc", "compiled", asked, free_mb=3972.0) == ["BF16"]
    assert all(".installing." not in r and ".replaced." not in r for r, _c in probed), probed
    assert probed[-1] == ("Other", "head")
