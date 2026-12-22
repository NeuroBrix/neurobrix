"""No test in this suite would SKIP where it should FAIL.

The rule was in the vacuous-guard register for days, and then committed in the
file written to enforce it: a module-level

    try:
        from x import a, b
        HAS = True
    except Exception:
        HAS = False

turns the absence of `b` -- the function under test, not yet written -- into
the same skip as the absence of the machine. Five red tests became five skips,
and a skip is invisible in a count. Nobody audits three hundred of them.

The parry is SCOPE, not removal. A test that needs Metal on a machine without
Metal must skip, and `import x` inside a catch-all fails only when `x` is
unimportable, which is exactly the environment fact a skip is for. What must
never be inside it is `from x import a`, because `a` is what the test is
about.

Runnable: PYTHONPATH=src python3 -m pytest tests/unit/tools/test_no_skip_hides_a_red.py -v
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from skips_that_hide_a_red import _swallowed_names, _catches_everything  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TESTS = ROOT / "tests"


_GUARDS_A_MODULE = """
try:
    import torch
except Exception:
    torch = None
"""

_GUARDS_NAMES = """
try:
    from neurobrix.triton.kernels.helpers import the_function_under_test
    HAS = True
except Exception:
    HAS = False
"""

_GUARDS_A_SPECIFIC_ERROR = """
try:
    from neurobrix.triton.kernels.helpers import a
except ImportError:
    a = None
"""


def _first_try(src):
    return next(n for n in ast.parse(src).body if isinstance(n, ast.Try))


def test_guarding_a_module_import_is_not_flagged():
    assert _swallowed_names(_first_try(_GUARDS_A_MODULE)) == [], (
        "`import torch` inside a catch-all is the legitimate form: it fails "
        "only when torch is unimportable, which is what a skip is for")


def test_guarding_a_name_import_is_flagged():
    swallowed = _swallowed_names(_first_try(_GUARDS_NAMES))
    assert swallowed == ["neurobrix.triton.kernels.helpers.the_function_under_test"], (
        "the name under test must be reported: its absence reading as a skip "
        "is the whole defect")


def test_a_narrow_except_is_not_a_catch_all():
    """Both directions on the handler, not only on the imports.

    `except ImportError` around a name import is a different statement from
    `except Exception`: it still swallows a missing name, but it does not
    swallow a broken module, and the scan's question is the catch-all.
    """
    node = _first_try(_GUARDS_A_SPECIFIC_ERROR)
    assert not any(_catches_everything(h) for h in node.handlers)
    node2 = _first_try(_GUARDS_NAMES)
    assert any(_catches_everything(h) for h in node2.handlers)


def test_no_file_in_this_suite_carries_the_pattern():
    """The suite-wide verdict, which the two tests above make readable.

    Without them this assertion is satisfiable by a scanner that finds
    nothing, which is what a scanner reporting zero over 193 files must be
    shown not to be.
    """
    offenders = []
    for path in sorted(TESTS.rglob("test_*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Try):
                continue
            if not any(_catches_everything(h) for h in node.handlers):
                continue
            swallowed = _swallowed_names(node)
            if swallowed:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} "
                                 f"swallows {swallowed[:3]}")
    assert not offenders, (
        "these files would skip where they should fail:\n  "
        + "\n  ".join(offenders)
        + "\n\nGuard the package import; import the names inside the tests.")


_NESTED_IN_A_FUNCTION = '''
import pytest

def test_something():
    try:
        import neurobrix  # the application: nbxtensor's host services
        from nbxtensor.nn.functional import scaled_dot_product_attention
    except Exception:
        pytest.skip("no machine")
    assert scaled_dot_product_attention is not None
'''

_NESTED_IN_A_CLASS = '''
import pytest

class TestSuite:
    try:
        from neurobrix.pytorch.prism.solver import PrismSolver
    except Exception:
        PrismSolver = None
'''


def test_a_swallowing_guard_nested_in_a_function_is_found_too(tmp_path):
    """The thing this guard guards CAN be nested: the common pytest form puts
    the try/except inside the test or the fixture, not at module level. A
    detector that reads `tree.body` alone sees none of those - the class the
    second reader names ("a guard that inspects only top-level structures when
    the thing it guards can be nested"), found in our own tree on 2026-09-16
    and reproduced here before the fix.

    Injection: the scan restored to `tree.body` → both of these read zero."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import skips_that_hide_a_red as S

    d = tmp_path / "tests"
    d.mkdir()
    (d / "test_nested_function.py").write_text(_NESTED_IN_A_FUNCTION)
    (d / "test_nested_class.py").write_text(_NESTED_IN_A_CLASS)
    (d / "test_module_level.py").write_text(_GUARDS_NAMES)
    found = S.risky_guards(d)
    names = sorted(p.name for p, _l, _s in found)
    assert names == ["test_module_level.py", "test_nested_class.py", "test_nested_function.py"], names


def test_a_guard_around_a_module_import_is_still_not_flagged_at_any_depth(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import skips_that_hide_a_red as S

    d = tmp_path / "tests"
    d.mkdir()
    (d / "test_ok.py").write_text('''
import pytest

def test_x():
    try:
        import torch
    except Exception:
        pytest.skip("no torch")
''')
    assert S.risky_guards(d) == []


_IMPORTS_IN_THE_HANDLER = '''
import pytest

def test_x():
    try:
        got = run_the_thing()
    except Exception as exc:
        from third_party.errors import ARefusal
        assert isinstance(exc, ARefusal), f"not a refusal: {exc}"
        pytest.skip("refused at codegen")
    assert got
'''

_IMPORTS_IN_A_NESTED_HANDLER = '''
import pytest

def test_x():
    try:
        try:
            got = run_the_thing()
        except ValueError:
            from neurobrix.triton.kernels.helpers import the_function_under_test
            got = the_function_under_test()
    except Exception:
        pytest.skip("no machine")
    assert got
'''


def test_an_import_in_the_handler_is_not_swallowed_by_it(tmp_path):
    """A handler's own import raises where the suite can see it.

    `except Exception as exc: from x import E; assert isinstance(exc, E)` is the
    opposite of the pattern under hunt - it NARROWS a broad catch by asserting
    the exception's type, and if `E` is gone the test errors loudly. Walking the
    whole `Try` node counted it anyway and the scan named a file that could not
    swallow anything (2026-09-16, `test_staged_dot_computes_not_merely_compiles`).
    `else` and `finally` are outside the protection for the same reason.

    Injection: walk the whole node again → this reads one finding instead of none.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import skips_that_hide_a_red as S

    d = tmp_path / "tests"
    d.mkdir()
    (d / "test_handler_import.py").write_text(_IMPORTS_IN_THE_HANDLER)
    assert S.risky_guards(d) == []


def test_an_import_in_a_nested_handler_inside_the_body_is_still_found(tmp_path):
    """The other side, which the fix must not give away: an inner handler sits
    INSIDE the outer try's body, so an ImportError there does reach the outer
    catch-all and does read as a skip."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
    import skips_that_hide_a_red as S

    d = tmp_path / "tests"
    d.mkdir()
    (d / "test_nested_handler.py").write_text(_IMPORTS_IN_A_NESTED_HANDLER)
    found = S.risky_guards(d)
    assert [s for _p, _l, s in found] == [["neurobrix.triton.kernels.helpers.the_function_under_test"]], found
