"""Guard 2 (chemin_voisin_oublie): undefined names, missing internal imports, and twin divergence.

Covers the recurring family (6 lessons: #3720, #3771, #3837, #3840, #3857, #3871):
- Every .py file in src/neurobrix/ has 0 unbound global reads (both at module level and inside scopes).
- Every internal `neurobrix.*` import resolves to an existing module and symbol (semantic-keyed downward-only baseline;
  two missing names on the same line are both reported without overwriting each other).
- Any function changed (added, modified, or purely deleted lines) in pytorch/ or triton/ whose twin exists in the
  other branch without being changed is flagged.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import lesson_guards  # noqa: E402


def test_no_undefined_name_in_any_branch_of_src():
    assert lesson_guards.check_undefined_names() == []


def test_no_new_missing_internal_import_in_src():
    base = lesson_guards.load_baseline()
    now = lesson_guards.check_internal_imports()
    new_offenders, stale = lesson_guards.compare_against_baseline(now, base.get("internal_imports", {}))
    assert new_offenders == [], "New missing internal imports:\n" + "\n".join(new_offenders)
    assert stale == [], "Fixed internal imports still in baseline (run tools/lesson_guards.py --update):\n" + "\n".join(stale)


def test_mutation_unbound_name_in_branch_and_module_level_are_caught(tmp_path):
    """Reproduces #3840 r3270 (branch) AND module-level read (`VALUE = ghost(os)`)."""
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    bad = pkg / "sample_flow.py"
    bad.write_text(
        "import os\n"
        "VALUE = ghost(os)\n"
        "def decode(num_beams: int, text: str) -> str:\n"
        "    if num_beams > 1:\n"
        "        return postprocess_text_output(text)\n"
        "    return text\n",
        encoding="utf-8",
    )
    findings = lesson_guards.check_undefined_names(pkg_root=pkg, repo_root=tmp_path)
    assert "src/neurobrix/sample_flow.py:2: unbound name 'ghost' at module level" in findings
    assert "src/neurobrix/sample_flow.py:5: unbound name 'postprocess_text_output' in decode" in findings


def test_mutation_two_missing_internal_imports_on_same_line_both_reported(tmp_path):
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "helper.py").write_text("def real_fn():\n    return 1\n", encoding="utf-8")
    caller = pkg / "caller.py"
    caller.write_text(
        "def rarely_called(flag: bool):\n"
        "    if flag:\n"
        "        from neurobrix.helper import ghost_a, ghost_b\n"
        "        return ghost_a(), ghost_b()\n"
        "    return 0\n",
        encoding="utf-8",
    )
    findings = lesson_guards.check_internal_imports(src_root=tmp_path / "src", pkg_name="neurobrix", repo_root=tmp_path)
    assert "src/neurobrix/caller.py::rarely_called::neurobrix.helper.ghost_a" in findings
    assert "src/neurobrix/caller.py::rarely_called::neurobrix.helper.ghost_b" in findings


def test_twin_divergence_flags_edit_and_pure_deletion_in_one_branch_only(tmp_path):
    pt = tmp_path / "src" / "neurobrix" / "pytorch" / "flow" / "video.py"
    tr = tmp_path / "src" / "neurobrix" / "triton" / "flow" / "video.py"
    pt.parent.mkdir(parents=True)
    tr.parent.mkdir(parents=True)
    pt.write_text("def step(x):\n    return x + 1\n", encoding="utf-8")
    tr.write_text("def step(x):\n    return x\n", encoding="utf-8")

    diff_edit = (
        "--- a/src/neurobrix/pytorch/flow/video.py\n"
        "+++ b/src/neurobrix/pytorch/flow/video.py\n"
        "@@ -2 +2 @@\n"
        "-    return x\n"
        "+    return x + 1\n"
    )
    assert lesson_guards.check_twin_divergence_from_diff(diff_edit, repo_root=tmp_path) == [
        "src/neurobrix/pytorch/flow/video.py:1: function 'step' changed without its twin src/neurobrix/triton/flow/video.py:1"
    ]

    # Pure deletion hunk (`@@ -2 +1,0 @@`) must also be caught
    diff_del = (
        "--- a/src/neurobrix/pytorch/flow/video.py\n"
        "+++ b/src/neurobrix/pytorch/flow/video.py\n"
        "@@ -2 +1,0 @@\n"
        "-    pass\n"
    )
    assert lesson_guards.check_twin_divergence_from_diff(diff_del, repo_root=tmp_path) == [
        "src/neurobrix/pytorch/flow/video.py:1: function 'step' changed without its twin src/neurobrix/triton/flow/video.py:1"
    ]

    # Updating both twins clears the finding
    diff_both = diff_edit + (
        "--- a/src/neurobrix/triton/flow/video.py\n"
        "+++ b/src/neurobrix/triton/flow/video.py\n"
        "@@ -2 +2 @@\n"
        "-    return x\n"
        "+    return x + 1\n"
    )
    assert lesson_guards.check_twin_divergence_from_diff(diff_both, repo_root=tmp_path) == []


def test_twin_divergence_is_advisory_for_legitimate_branch_specific_change(tmp_path, monkeypatch, capsys):
    """Legitimate branch-specific edit (e.g. PyTorch-only copied_by_torch) is signaled without refusing."""
    pt = tmp_path / "src" / "neurobrix" / "pytorch" / "prism" / "memory.py"
    tr = tmp_path / "src" / "neurobrix" / "triton" / "prism" / "memory.py"
    pt.parent.mkdir(parents=True)
    tr.parent.mkdir(parents=True)
    pt.write_text("def estimate_peak_memory(copied_by_torch=True):\n    return 1 if copied_by_torch else 0\n", encoding="utf-8")
    tr.write_text("def estimate_peak_memory(storage_copied=True):\n    return 1 if storage_copied else 0\n", encoding="utf-8")

    diff_pt_only = (
        "--- a/src/neurobrix/pytorch/prism/memory.py\n"
        "+++ b/src/neurobrix/pytorch/prism/memory.py\n"
        "@@ -2 +2 @@\n"
        "-    return 0\n"
        "+    return 1 if copied_by_torch else 0\n"
    )
    monkeypatch.setattr(lesson_guards, "_git_diff_against_base", lambda *a, **kw: diff_pt_only)
    monkeypatch.setattr(lesson_guards, "check_flags_and_families", lambda: [])
    monkeypatch.setattr(lesson_guards, "check_undefined_names", lambda: [])
    monkeypatch.setattr(lesson_guards, "check_internal_imports", lambda: {})
    monkeypatch.setattr(lesson_guards, "check_container_gets", lambda: {})
    monkeypatch.setattr(lesson_guards, "check_swallowed_contract_refusal", lambda: {})
    monkeypatch.setattr(
        lesson_guards,
        "load_baseline",
        lambda: {"internal_imports": {}, "container_gets": {}, "swallowed_contract_refusal": {}},
    )

    refusals, advisories = lesson_guards.run_pregate_guards(repo_root=tmp_path)
    assert refusals == []
    assert any(
        a.startswith("AVIS jumeau: ") and "estimate_peak_memory" in a and "triton/prism/memory.py:1" in a
        for a in advisories
    ), advisories

    orig_check = lesson_guards.check_twin_divergence_from_diff
    monkeypatch.setattr(lesson_guards, "check_twin_divergence_from_diff", lambda d, **kw: orig_check(d, repo_root=tmp_path))
    rc = lesson_guards.main(["--check-twins"])
    out = capsys.readouterr().out
    assert rc == 0
    assert any(
        ln.startswith("AVIS jumeau: ") and "estimate_peak_memory" in ln
        for ln in out.splitlines()
    ), out

    import brick_ratchet

    monkeypatch.setattr(brick_ratchet, "measure", lambda repo, cfg: {})
    monkeypatch.setattr(brick_ratchet, "offenders", lambda st, cfg: {})
    monkeypatch.setattr(brick_ratchet, "check", lambda found, base: [])
    monkeypatch.setattr(brick_ratchet, "header", lambda found: "ok")
    orig_pregate = lesson_guards.run_pregate_guards
    monkeypatch.setattr(lesson_guards, "run_pregate_guards", lambda *a, **kw: orig_pregate(repo_root=tmp_path))
    rc_ratchet = brick_ratchet.main([])
    captured = capsys.readouterr()
    assert rc_ratchet == 0
    assert any(
        ln.startswith("AVIS jumeau: ") and "estimate_peak_memory" in ln
        for ln in captured.err.splitlines()
    ), captured.err


def test_twin_divergence_missing_base_ref_emits_explicit_notice(monkeypatch, capsys):
    """When origin/main is absent, pre-gate emits an explicit AVIS jumeau notice instead of silence."""
    monkeypatch.setattr(lesson_guards, "_git_diff_against_base", lambda *a, **kw: None)
    monkeypatch.setattr(lesson_guards, "check_flags_and_families", lambda: [])
    monkeypatch.setattr(lesson_guards, "check_undefined_names", lambda: [])
    monkeypatch.setattr(lesson_guards, "check_internal_imports", lambda: {})
    monkeypatch.setattr(lesson_guards, "check_container_gets", lambda: {})
    monkeypatch.setattr(lesson_guards, "check_swallowed_contract_refusal", lambda: {})
    monkeypatch.setattr(
        lesson_guards,
        "load_baseline",
        lambda: {"internal_imports": {}, "container_gets": {}, "swallowed_contract_refusal": {}},
    )
    expected = "AVIS jumeau: base origin/does-not-exist introuvable, controle non joue"
    refusals, advisories = lesson_guards.run_pregate_guards(base_ref="origin/does-not-exist")
    assert refusals == []
    assert advisories == [expected]

    rc_all = lesson_guards.main(["--base", "origin/does-not-exist"])
    out_all = capsys.readouterr().out
    assert rc_all == 0
    assert any(ln == expected for ln in out_all.splitlines()), out_all

    rc_explicit = lesson_guards.main(["--check-twins", "--base", "origin/does-not-exist"])
    out_explicit = capsys.readouterr().out
    assert rc_explicit == 1
    assert "origin/does-not-exist" in out_explicit
