"""Every table of certificates the engine ships is written one line a key: a merge, a review and a code scanner read what
changed, not twelve million lines of layout. The writer of the library writes them so
(`nbxtensor.ops.autotune_certified.write_document`); a table put here by hand another way turns this RED."""
import json
from pathlib import Path

import pytest

import neurobrix

TABLES = sorted((Path(neurobrix.__file__).parent / "config" / "autotune").rglob("*.json"))


def _tables():
    for path in TABLES:
        text = path.read_text(encoding="utf-8")
        if '"nbx-autotune-certified/' in text[:4000]:
            yield path, text


def test_the_tables_are_found():
    assert len(list(_tables())) > 50


@pytest.mark.parametrize("path, text", [pytest.param(*table, id=f"{table[0].parent.name}/{table[0].stem}") for table in _tables()])
def test_each_key_has_one_line_and_each_line_one_key(path, text):
    entries = json.loads(text)["entries"]
    lines = {line.strip().removesuffix(",") for line in text.splitlines()}
    for key, value in entries.items():
        assert f"{json.dumps(key)}: {json.dumps(value, separators=(',', ':'))}" in lines, f"{path.name}: {key} is not on one line"
    assert text.count("\n") <= len(entries) + 40, "the head of a table is short, and a key has one line"
