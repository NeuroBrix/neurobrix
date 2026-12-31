"""Tests ensuring fork pull requests and guard bypasses cannot reach self-hosted runner labels."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("selfhosted_guard_check", ROOT / "scripts/ci/selfhosted_guard_check.py")
guard = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(guard)


def test_fork_pr_cannot_reach_self_hosted_labels(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yml"
    bad.write_text(
        """on: [pull_request, push]
jobs:
  hosted: {runs-on: ubuntu-24.04, steps: [{run: echo ok}]}
  expr_fallback: {runs-on: "${{ inputs.runner }}", steps: [{run: echo bad}]}
  mac_weak_if: {runs-on: [self-hosted, nbx-macos], if: "github.event_name == 'push'", steps: [{run: echo bad}]}
  matrix_include:
    runs-on: ${{ matrix.os }}
    strategy: {matrix: {os: [ubuntu-24.04], include: [{os: [self-hosted, nbx-macos]}]}}
    steps: [{run: echo bad}]
""",
        encoding="utf-8",
    )
    found = guard.offenders(bad)
    assert len(found) == 3
    assert guard.main([str(bad)]) == 1


def test_guard_rejects_or_bypass_and_nested_interpolation(tmp_path: Path) -> None:
    bypasses = tmp_path / "bypasses.yml"
    bypasses.write_text(
        f"""on: [pull_request, push, workflow_dispatch]
jobs:
  or_left:
    runs-on: [self-hosted, nbx-linux]
    if: "true || ({guard.GUARD})"
    steps: [{{run: echo bad}}]
  or_right:
    runs-on: [self-hosted, nbx-linux]
    if: "({guard.GUARD}) || github.event_name == 'pull_request'"
    steps: [{{run: echo bad}}]
  nested_expr:
    runs-on: [self-hosted, nbx-macos]
    if: "{guard.GUARD} && (${{{{ !cancelled() }}}})"
    steps: [{{run: echo bad}}]
""",
        encoding="utf-8",
    )
    found = guard.offenders(bypasses)
    assert len(found) == 3, found
    assert guard.main([str(bypasses)]) == 1


def test_guarded_fallback_workflow_passes(tmp_path: Path) -> None:
    good = tmp_path / "good.yml"
    good.write_text(
        f"""on: [pull_request, push, workflow_dispatch]
jobs:
  hosted: {{runs-on: macos-15, steps: [{{run: echo ok}}]}}
  fallback:
    runs-on: "${{{{ inputs.runner }}}}"
    if: >-
      {guard.GUARD} && github.event_name == 'workflow_dispatch'
    steps: [{{run: echo ok}}]
""",
        encoding="utf-8",
    )
    assert guard.offenders(good) == []
    assert guard.main([str(good)]) == 0


def test_all_repo_workflows_pass_guard() -> None:
    wfs = sorted((ROOT / ".github/workflows").glob("*.yml"))
    assert wfs
    assert guard.main([str(p) for p in wfs]) == 0
