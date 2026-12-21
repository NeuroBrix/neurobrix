"""A replay slab size stored by the rule that counted a runtime sweep as the step's memory is not served again.

The replayer keeps each bucket's slab size across processes (`triton/replay.py::_store_slab_size`), so a warm restart
records straight away at the stored size. Under the previous rule ("first-fit-extent/1") the size was measured over a
first run during which kernels with no certified setting swept, and the sweep's scratch (`do_bench`'s 256 MiB flush and
the candidates) was counted: a 1 MB lm_head plan was stored as 269 MB and, served again, held that memory for the
plan's life in every later process. The library now keeps a sweep out of the measurement
(`nbxtensor.memory.slab.unmeasured`), and the rule a size is stored under says so: a size from the old rule is
measured again, never served.

What this test would do if the code were wrong: the rule left at "first-fit-extent/1" (the inflated sizes served to
every warm restart) -> red; a size stored under the rule in force not served -> red. No device."""
import hashlib
import json

import pytest

from neurobrix.triton import replay as R


class _Seq:
    dag = {"component_name": "lm_head"}


@pytest.fixture
def size_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path))
    return tmp_path


def _stored_under(rule: str, sig: tuple) -> str:
    return hashlib.sha256(repr((rule, sig)).encode()).hexdigest()[:16]


def test_a_size_stored_by_the_rule_that_counted_a_sweep_is_measured_again(size_dir):
    sig = ("bucket", 1)
    (size_dir / "lm_head.json").write_text(json.dumps({_stored_under("first-fit-extent/1", sig): 269 * 2 ** 20}))
    assert R._load_slab_size(_Seq(), sig) is None, (
        "a slab size measured with a runtime sweep counted in it was served again: the plan would hold the sweep's "
        "scratch for its life")


def test_a_size_stored_by_the_rule_in_force_is_served(size_dir):
    sig = ("bucket", 1)
    R._store_slab_size(_Seq(), sig, 2 ** 20)
    assert R._load_slab_size(_Seq(), sig) == 2 ** 20
