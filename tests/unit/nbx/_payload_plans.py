"""A plan drawn from a container's planning data is the plan drawn from the container, save for one thing it says: the
planning data holds no weight, so it states that their float16 range is not checked where the container states that
every weight fits it."""
from __future__ import annotations

CHECKED, UNCHECKED = "every weight fits float16", "their float16 range is NOT checked"


def _reasons(record):
    return {c["name"]: c["dtype_reason"] for c in record["components"]}


def _without_reasons(record):
    return {**record, "components": [{k: v for k, v in c.items() if k != "dtype_reason"} for c in record["components"]]}


def assert_the_same_plan(from_container, from_payload):
    """The two records are equal but for that one statement, made on each component carried in float16."""
    assert _without_reasons(from_container) == _without_reasons(from_payload)
    read, unread = _reasons(from_container), _reasons(from_payload)
    carried = {name for name, reason in read.items() if reason and CHECKED in reason}
    assert carried and all(UNCHECKED in unread[name] for name in carried), (read, unread)
    assert {n: r for n, r in read.items() if n not in carried} == {n: r for n, r in unread.items() if n not in carried}
