"""`neurobrix inspect` shows a container's own licence and the notice of each work of another author it holds (contract 2.1,
`manifest.json` `third_party_notices`), word for word: through the real command, on a container the test writes."""
from __future__ import annotations

import json
import sys

import pytest

from neurobrix.cli import main
from neurobrix.core.config.container_contract import ContractRefusal

TEXT = "Some License\n\n" + "".join(f"{n}. You may do {n} things with \u201cthe work\u201d.\n" for n in range(350))


def _notice(n, **said):
    return {"component": f"part_{n}", "license": f"license-{n}", "copyright": f"Copyright {n}; Built with work {n}.", "modified": bool(n % 2),
            "source": f"https://example.org/{n}", "text": f"{TEXT}end of {n}", **said}


def _inspect(root, monkeypatch, capsys, *flags, **manifest):
    root = root / "demo-llm"
    (root / "components" / "model").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({
        "model_name": "demo-llm", "nbx_container_version": "0.2.0", "family": "llm", "license": "some-license", "components": {}, **manifest}), encoding="utf-8")
    (root / "topology.json").write_text(json.dumps({"flow": {"type": "autoregressive"}, "components": {}}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["neurobrix", "inspect", str(root), *flags])
    try:
        main()
    except SystemExit as e:
        assert not e.code
    return capsys.readouterr().out


def test_thirteen_notices_are_named_and_their_licenses_given_whole_when_asked(tmp_path, monkeypatch, capsys):
    notices = [_notice(n) for n in range(13)]
    assert len(TEXT) > 11000
    short = _inspect(tmp_path / "a", monkeypatch, capsys, third_party_notices=notices)
    assert "\nLicense: some-license\n" in short and "Works of other authors (13):" in short and "--licenses" in short
    for n in range(13):
        assert f"  - part_{n}: license-{n}, {'modified' if n % 2 else 'as its author published it'}, from https://example.org/{n}\n" \
               f"    Copyright {n}; Built with work {n}.\n" in short
    assert "You may do" not in short
    whole = _inspect(tmp_path / "b", monkeypatch, capsys, "--licenses", third_party_notices=notices)
    assert all(notice["text"] in whole for notice in notices) and "--licenses" not in whole


def test_the_record_holds_every_notice_whole(tmp_path, monkeypatch, capsys):
    notices = [_notice(0), _notice(1, copyright=None)]
    record = json.loads(_inspect(tmp_path, monkeypatch, capsys, "--json", third_party_notices=notices))
    assert record["license"] == "some-license" and record["third_party_notices"] == notices


def test_a_container_of_its_creator_alone_shows_its_license(tmp_path, monkeypatch, capsys):
    told = _inspect(tmp_path / "a", monkeypatch, capsys)
    assert "\nLicense: some-license\n" in told and "other authors" not in told and "--licenses" not in told
    assert json.loads(_inspect(tmp_path / "b", monkeypatch, capsys, "--json"))["third_party_notices"] == []


def test_a_notice_without_a_sentence_of_its_author_shows_none(tmp_path, monkeypatch, capsys):
    told = _inspect(tmp_path, monkeypatch, capsys, third_party_notices=[_notice(0, copyright=None)])
    assert "part_0" in told and "None" not in told


@pytest.mark.parametrize("missing", ["component", "license", "copyright", "modified", "source", "text"])
def test_what_a_notice_lacks_is_refused_by_name(missing):
    from neurobrix.core.config.notices import notices_of
    broken = {k: v for k, v in _notice(1).items() if k != missing}
    with pytest.raises(ContractRefusal, match=rf"third_party_notices\[1\] has no '{missing}'"):
        notices_of({"third_party_notices": [_notice(0), broken]})


def test_an_empty_list_and_a_missing_license_are_refused():
    from neurobrix.core.config.notices import lines_of, notices_of
    with pytest.raises(ContractRefusal, match="is empty"):
        notices_of({"third_party_notices": []})
    with pytest.raises(ContractRefusal, match="has no 'license'"):
        list(lines_of({}, False))
