"""A container's `specialties` (a list of strings in its manifest) are read by ONE core reader,
`core.runtime.capabilities.container_specialties`, for every surface (`list --json`, `info --json`,
`GET /v1/capabilities`) and both branches. The engine exposes the declaration and does not judge it
against a vocabulary: an absent key is `[]`; a value that is not a list of strings is `[]` with one
stderr line naming the model, never dropped in silence and never on stdout (a `--json` record).

What it would do if the code were wrong: the declared list replaced or filtered (red on the list case);
a malformed value passed through or silently emptied (red on the warning case); the warning on stdout
(red: stdout must stay empty)."""
import pytest

from neurobrix.core.runtime.capabilities import container_specialties


def test_an_absent_key_is_an_empty_list(capsys):
    assert container_specialties({"family": "llm"}, "org/m") == []
    assert container_specialties(None, "org/m") == []
    out, err = capsys.readouterr()
    assert out == "" and err == ""


def test_a_list_of_strings_is_returned_as_the_manifest_says_it(capsys):
    declared = ["code", "reasoning", "not-in-any-vocabulary"]
    got = container_specialties({"specialties": declared}, "org/m")
    assert got == declared and got is not declared          # a copy: the caller cannot mutate the manifest
    assert container_specialties({"specialties": []}, "org/m") == []
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("value", ["code", ["code", 3], {"a": 1}, None, 7, [["code"]]])
def test_a_malformed_value_is_empty_with_one_stderr_line_naming_the_model(capsys, value):
    assert container_specialties({"specialties": value}, "org/broken-model") == []
    out, err = capsys.readouterr()
    assert out == ""
    lines = err.splitlines()
    assert len(lines) == 1 and "org/broken-model" in lines[0] and "specialties" in lines[0]


@pytest.mark.parametrize("manifest", [[], ["code"], "text", 3])
def test_a_manifest_that_is_not_an_object_is_empty_and_said(capsys, manifest):
    assert container_specialties(manifest, "org/odd-manifest") == []
    out, err = capsys.readouterr()
    assert out == "" and len(err.splitlines()) == 1 and "org/odd-manifest" in err


@pytest.mark.parametrize("raw", [b"\xff\xfe not utf-8", b"{not json", b"[1, 2]"])
def test_an_unreadable_installed_manifest_is_said_with_the_model_s_name(tmp_path, capsys, raw):
    from neurobrix.core.runtime.capabilities import installed_manifest
    (tmp_path / "manifest.json").write_bytes(raw)
    assert installed_manifest(tmp_path, "org/damaged") == {}
    out, err = capsys.readouterr()
    assert out == "" and len(err.splitlines()) == 1 and "org/damaged" in err


def test_a_readable_installed_manifest_is_returned_whole(tmp_path, capsys):
    from neurobrix.core.runtime.capabilities import installed_manifest
    (tmp_path / "manifest.json").write_text('{"family": "llm", "specialties": ["code"]}')
    assert installed_manifest(tmp_path, "org/m") == {"family": "llm", "specialties": ["code"]}
    assert capsys.readouterr().err == ""
