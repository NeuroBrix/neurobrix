"""The Triton step-c copies that still import the PyTorch branch's libraries only get fewer.

`sepc_copy_modules.json` lists, under `torch_import_under_triton`, the Triton copies step b kept verbatim with their
dead PyTorch path: each is a direct import of torch or of `neurobrix.pytorch` under `triton/`, marked strict xfail by
the guards that walk the Triton files (a copy that becomes clean turns its mark red, so its entry leaves). Nothing
there stops the list from growing. This ratchet does: the list holds at most CEILING copies, and when it holds fewer,
CEILING is lowered to the new count in the same change. Step c brings it to 0 before the release (the release gate
refuses a release while any list holds a module).

What this test does if the code is wrong: a copy is added to the list (red: more than CEILING); a copy leaves the list
and CEILING stays where it was (red: lower it)."""
from __future__ import annotations

from tests.unit.separation import sepc_copy_marks

#: the copies listed on 2026-12-08: 28 after the dead image_gen copy was deleted, 0 once the Triton branch imports
#: torch nowhere. Only ever lowered.
CEILING = 0


def test_the_triton_copies_torch_imports_only_shrink():
    held = len(sepc_copy_marks.listed("torch_import_under_triton"))
    assert held <= CEILING, (f"torch_import_under_triton holds {held} Triton copies, more than its ceiling {CEILING}: "
                             f"a Triton file may not take the PyTorch branch's libraries; this list only shrinks")
    assert held == CEILING, (f"torch_import_under_triton holds {held} Triton copies, under its ceiling {CEILING}: "
                             f"lower CEILING to {held} in this change, so the list cannot grow back")
