"""THE TWO RESOLUTIONS OF A VENDOR-FILE KEY resolve one table alike: the PyTorch branch's twin
(`neurobrix.pytorch.prism.hardware_facts.merged`, which never imports nbxtensor: red line 34) and the library's
(`nbxtensor.backend.device_files.merged`, the Triton branch's). One order on both:

    stated  >  read  >  measured once  >  how the branch launches  >  documented  >  policy.

A key no level answers is absent from both; on the PyTorch branch its reader refuses it by name (the twin requires no
key itself: no caller of the PyTorch branch asks it to). The same table is fed to both: entries at every rank and a
conflict at each adjacent pair of ranks that can share a key. Each rank writes values of its own (stated 1xxx, read 2xxx, measured 3xxx,
documented 5xxx, policy 6xxx; the launch fact is the library's `False`), so a resolved value names the rank it came
from: both resolutions must give the same value from the same rank. This
test lives outside pytorch/: the PyTorch module itself never imports the library.

How the branch launches and a documented value never share a key (the library's tables map `async_release` to
`memory.async_release` and the documented facts to the page granule and the shared memory), so that pair has no
conflict to hold; launch > policy and documented > policy are held instead.

Injection: drop the documented rank of the twin's `merged` -> the documented-over-policy case is red."""
from __future__ import annotations

import pytest

from nbxtensor.backend import backend_constants, device_files
from neurobrix.pytorch.prism import hardware_facts as torch_side

BACKEND = "hip"
LAUNCH = backend_constants.LAUNCH[BACKEND]


def _fact(value, source="a driver call"):
    return {"value": value, "source": source}


def _policy(**form):
    return dict(form, source="a test policy")


#: name -> (stated file, {facts, documented, refused}, measured, policies, {key: the rank it must resolve from})
CASES = {
    "stated>read, read>measured, measured>launch": (
        {"memory": {"state_page_granule_bytes": 1001}},
        {"facts": {"state_page_granule_bytes": _fact(2001), "shared_memory_per_block_bytes": _fact(2002),
                   "device_memory_budget_bytes": _fact(100_000)}},
        {"memory": {"max_shared_memory_per_block": 3002, "async_release": 3003, "measured_only": 3004}},
        {"memory.policy_fraction": _policy(fraction_of_device_memory=0.5)},
        {"memory.state_page_granule_bytes": "stated", "memory.max_shared_memory_per_block": "read",
         "memory.async_release": "measured", "memory.measured_only": "measured", "memory.policy_fraction": "policy"},
    ),
    "read>documented, documented>policy, launch>policy": (
        {},
        {"facts": {"shared_memory_per_block_bytes": _fact(2002)},
         "documented": {"state_page_granule_bytes": _fact(5001, "documented:a vendor page"),
                        "shared_memory_per_block_bytes": _fact(5002, "documented:a vendor page")}},
        None,
        {"memory.state_page_granule_bytes": _policy(per_backend={BACKEND: 6001}),
         "memory.async_release": _policy(value=6002),
         "memory.policy_value": _policy(value=6003),
         "memory.policy_elsewhere": _policy(per_backend={"metal": 6004}),
         "memory.policy_fraction": _policy(fraction_of_device_memory=0.5)},
        {"memory.state_page_granule_bytes": "documented", "memory.max_shared_memory_per_block": "read",
         "memory.async_release": "launch", "memory.policy_value": "policy"},
    ),
}

RANK_OF_THOUSAND = {1: "stated", 2: "read", 3: "measured", 5: "documented", 6: "policy"}


def _rank(value):
    if value is LAUNCH["async_release"]["value"] and isinstance(value, bool):
        return "launch"
    if isinstance(value, int) and not isinstance(value, bool):
        return RANK_OF_THOUSAND.get(value // 1000, "policy")      # a fraction of the budget: the policy's
    return None


def _both(stated, facts, measured, policies):
    library = device_files.merged(stated, facts, measured, policies, backend=BACKEND)
    # the library applies its own policies (`backend_constants.POLICIES`, the Triton branch's) under the caller's; the
    # twin is handed them, as it is handed how the branch launches
    twin = torch_side.merged(stated, facts, measured, {**backend_constants.POLICIES, **(policies or {})},
                             backend=BACKEND, launch=LAUNCH)
    return library, twin


@pytest.mark.parametrize("case", sorted(CASES))
def test_both_resolutions_give_the_same_value_from_the_same_rank(case):
    stated, facts, measured, policies, expected = CASES[case]
    library, twin = _both(stated, facts, measured, policies)
    assert twin == library
    for key, rank in expected.items():
        found, value = torch_side._value(twin, key)
        assert found and _rank(value) == rank, (key, value, rank)
    assert not torch_side._value(twin, "memory.policy_elsewhere")[0]       # a policy for another backend: none
    if "device_memory_budget_bytes" not in (facts.get("facts") or {}):
        assert not torch_side._value(twin, "memory.policy_fraction")[0]    # no memory read: no fraction applies


def test_a_policy_without_its_source_is_refused_by_both():
    bare = {"memory.x": {"value": 1}}
    with pytest.raises(ValueError, match="states no source"):
        device_files.merged({}, None, None, bare, backend=BACKEND)
    with pytest.raises(ValueError, match="states no source"):
        torch_side.merged({}, None, None, bare, backend=BACKEND, launch=LAUNCH)


def test_a_measured_empty_table_is_kept_whole_by_both():
    """A probe that measured an empty table (no op holds a workspace) is a measured answer: both resolutions keep the
    key, with its `{}`, rather than walk the table leaf by leaf and resolve no key at all."""
    measured = {"memory": {"compiled_op_workspace": {}}}
    library, twin = _both({}, None, measured, {})
    assert twin["memory"]["compiled_op_workspace"] == {}
    assert library == twin
