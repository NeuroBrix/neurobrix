"""`info --json` publishes the container versions this engine loads, read from the constants its loader checks
(nbx/spec.py), never a second copy: a front end offers "update this model" below the range and "update the engine"
above it without loading anything.

What it would do if the code were wrong: no key (red: KeyError); a copy typed in info.py instead of the loader's
constants (red: the constants are moved here and the record follows them)."""
from neurobrix.cli.commands import info as I
from neurobrix.nbx import spec


def test_the_record_carries_the_loaders_range():
    rec = I.info_record(None)
    assert rec["supported_container_versions"] == {"min": spec.MIN_SUPPORTED_NBX_CONTAINER_VERSION,
                                                   "max": spec.MAX_SUPPORTED_NBX_CONTAINER_VERSION}


def test_the_range_is_read_from_the_loaders_constants(monkeypatch):
    monkeypatch.setattr(spec, "MIN_SUPPORTED_NBX_CONTAINER_VERSION", "0.1")
    monkeypatch.setattr(spec, "MAX_SUPPORTED_NBX_CONTAINER_VERSION", "0.9")
    assert I.info_record(None)["supported_container_versions"] == {"min": "0.1", "max": "0.9"}
