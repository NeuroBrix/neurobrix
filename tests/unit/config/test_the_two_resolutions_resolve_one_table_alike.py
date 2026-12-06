"""THE TWO RESOLUTIONS OF A VENDOR-FILE KEY resolve one table alike: the PyTorch branch's twin
(`neurobrix.pytorch.prism.hardware_facts.merged`, which never imports nbxtensor: red line 34) and the library's
(`nbxtensor.backend.device_files.merged`, the Triton branch's). One order on both:

    stated  >  read  >  measured once  >  how the branch launches  >  documented  >  policy  >  refused by name.

The same table is fed to both: entries at every rank, a conflict at each adjacent pair of ranks that can share a key,
and required keys nothing answers. Each rank writes values of its own (stated 1xxx, read 2xxx, measured 3xxx,
documented 5xxx, policy 6xxx; the launch fact is the library's `False`), so a resolved value names the rank it came
from: both resolutions must give the same value from the same rank, and refuse the same key in the same words. This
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


def _both(stated, facts, measured, policies, required=()):
    library = device_files.merged(stated, facts, measured, policies, backend=BACKEND, required=required)
    twin = torch_side.merged(stated, facts, measured, policies, backend=BACKEND, launch=LAUNCH, required=required)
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


@pytest.mark.parametrize("key,refused", [
    ("memory.nothing_answers", {}),                                          # no level, no fact
    ("memory.state_page_granule_bytes", {}),                                 # a fact nothing read
    ("memory.state_page_granule_bytes", {"state_page_granule_bytes": {"why": "no HSA runtime", "source": "hsa"}}),
    ("memory.max_shared_memory_per_block", {"*": {"why": "no backend in force", "source": "*"}}),
])
def test_both_resolutions_refuse_a_required_key_nothing_answers_in_the_same_words(key, refused):
    facts = {"facts": {}, "refused": refused}
    with pytest.raises(device_files.DeviceKeyUnresolved) as library:
        device_files.merged({}, facts, None, {}, backend=BACKEND, required=(key,))
    with pytest.raises(torch_side.DeviceKeyUnresolved) as twin:
        torch_side.merged({}, facts, None, {}, backend=BACKEND, launch=LAUNCH, required=(key,))
    assert (twin.value.key, twin.value.where, twin.value.why) == \
        (library.value.key, library.value.where, library.value.why)
    assert str(twin.value) == str(library.value)
    assert isinstance(twin.value, LookupError) and isinstance(library.value, LookupError)


def test_a_policy_without_its_source_is_refused_by_both():
    bare = {"memory.x": {"value": 1}}
    with pytest.raises(ValueError, match="states no source"):
        device_files.merged({}, None, None, bare, backend=BACKEND)
    with pytest.raises(ValueError, match="states no source"):
        torch_side.merged({}, None, None, bare, backend=BACKEND, launch=LAUNCH)


@pytest.mark.xfail(strict=True, reason="OPEN (library): merged takes a measured mapping leaf by leaf, so a probe that "
                                       "measured an empty table (no op holds a workspace) resolves to no key at all")
def test_a_measured_empty_table_is_kept_whole_by_both():
    measured = {"memory": {"compiled_op_workspace": {}}}
    library, twin = _both({}, None, measured, {})
    assert twin["memory"]["compiled_op_workspace"] == {}
    assert library == twin
