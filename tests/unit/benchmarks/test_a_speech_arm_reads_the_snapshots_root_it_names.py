"""A speech benchmark arm that names its own snapshots root hands that root to its child.

`bench_stt.py --arm NAME K=V,...` runs each vendor arm's child with the arm's variables added to the parent's
environment. The faster-whisper and transformers children read their model from the root passed on their command
line, so that root must be resolved from the same environment the child gets: an arm setting
`NEUROBRIX_HF_SNAPSHOTS` reads there, an arm that sets nothing reads the configured root. Nothing is run: the child
launch is replaced by a recorder (no card, no network, no model).
"""
from pathlib import Path

import pytest

from benchmarks.harness import bench_stt

ARMS = [(bench_stt.run_once_fwhisper, {"FW_MODEL": "org/whisper", "FW_PYTHON": "python"}),
        (bench_stt.run_once_transformers, {"TF_MODEL": "org/whisper", "TF_PYTHON": "python"})]


def _root_handed_to_the_child(monkeypatch, runner, arm_env):
    seen = {}

    def record(args, arm_env, tag, outdir, py, script, argv):
        seen["argv"] = argv
        return {}

    monkeypatch.setattr(bench_stt, "_run_venv_script", record)
    runner(type("Args", (), {"audio": "clip.wav"})(), arm_env, "tag", Path("."))
    return seen["argv"][-1]


@pytest.mark.parametrize("runner,arm_env", ARMS, ids=["fwhisper", "transformers"])
def test_an_arm_override_of_the_snapshots_root_reaches_the_child(monkeypatch, tmp_path, runner, arm_env):
    monkeypatch.setenv("NEUROBRIX_HF_SNAPSHOTS", str(tmp_path / "parent"))
    arm = dict(arm_env, NEUROBRIX_HF_SNAPSHOTS=str(tmp_path / "arm"))
    assert _root_handed_to_the_child(monkeypatch, runner, arm) == str(tmp_path / "arm")


@pytest.mark.parametrize("runner,arm_env", ARMS, ids=["fwhisper", "transformers"])
def test_an_arm_without_an_override_reads_the_configured_root(monkeypatch, tmp_path, runner, arm_env):
    monkeypatch.setenv("NEUROBRIX_HF_SNAPSHOTS", str(tmp_path / "parent"))
    assert _root_handed_to_the_child(monkeypatch, runner, dict(arm_env)) == str(tmp_path / "parent")
    monkeypatch.delenv("NEUROBRIX_HF_SNAPSHOTS")
    assert _root_handed_to_the_child(monkeypatch, runner, dict(arm_env)) == str(bench_stt.snapshots_root())
