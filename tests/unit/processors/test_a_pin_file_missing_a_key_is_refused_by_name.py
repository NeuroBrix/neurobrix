"""The espeak_ng equality grade names the pin file and the missing key instead of failing on an unbound name."""
import importlib.util
from pathlib import Path

import pytest

_GRADE = Path(__file__).resolve().parents[3] / "src/neurobrix/processors/espeak_ng/equality/grade.py"
_spec = importlib.util.spec_from_file_location("espeak_equality_grade_pin", _GRADE)
grade = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grade)


def test_a_pin_file_missing_a_key_is_refused_by_name(tmp_path, monkeypatch):
    pin = tmp_path / "archive_pin.py"
    pin.write_text('PIN = {"name": "x", "size": 1}\n', encoding="utf-8")
    monkeypatch.setattr(grade, "PIN", str(pin))
    with pytest.raises(SystemExit) as refused:
        grade.load_pin()
    assert str(pin) in str(refused.value) and "'sha256'" in str(refused.value)
