"""Guard 5 (chemin_neuf_sans_essai): added executable lines hit by 0 tests are reported with file:line.

Covers the recurring family (3 lessons: #3703 r3156, #3714 r3148, #3717 r3155):
- Runs pytest under stdlib `sys.settrace` + `threading.settrace` (with fast non-target frame filtering).
- Ignores docstrings, comments, blank lines, and non-executable multi-line closing parentheses.
- Records lines executed inside worker threads (`threading.Thread`).
- Mutation proof: adding an untested branch reports its exact `file:line`; covering it clears it.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import lesson_guards  # noqa: E402


def test_untested_branch_caught_while_multiline_call_and_thread_have_no_false_positives(tmp_path):
    pkg = tmp_path / "src" / "neurobrix"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "demo_branch.py"
    mod.write_text(
        "\"\"\"Module docstring.\"\"\"\n"
        "import threading\n"
        "def decide(x: int) -> int:\n"
        "    # comment line\n"
        "    if x > 0:\n"
        "        out = []\n"
        "        t = threading.Thread(\n"
        "            target=lambda: out.append(x * 2),\n"
        "        )\n"
        "        t.start()\n"
        "        t.join()\n"
        "        return out[0]\n"
        "    return -1\n",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_demo.py"
    test_file.write_text(
        "from neurobrix.demo_branch import decide\n"
        "def test_positive():\n"
        "    assert decide(3) == 6\n",
        encoding="utf-8",
    )

    lines = mod.read_text(encoding="utf-8").splitlines()
    diff = (
        "--- /dev/null\n"
        "+++ b/src/neurobrix/demo_branch.py\n"
        f"@@ -0,0 +1,{len(lines)} @@\n"
        + "".join(f"+{ln}\n" for ln in lines)
    )
    fast_args = ["-q", "-o", "addopts=", "-p", "no:cacheprovider", str(test_file)]
    rc, untested = lesson_guards.find_untested_diff_lines(diff, fast_args, repo_root=tmp_path)
    assert rc == 0
    assert untested == ["src/neurobrix/demo_branch.py:13: untested added line: return -1"]

    # Now add a test covering the negative branch -> 0 untested lines
    test_file.write_text(
        "from neurobrix.demo_branch import decide\n"
        "def test_both():\n"
        "    assert decide(3) == 6\n"
        "    assert decide(-2) == -1\n",
        encoding="utf-8",
    )
    rc2, untested2 = lesson_guards.find_untested_diff_lines(diff, fast_args, repo_root=tmp_path)
    assert rc2 == 0
    assert untested2 == []
