"""Attention operands that disagree in dtype are aligned by ONE decision, the DtypeEngine's
`attention_operand_dtypes`, under the hardware profile's `precision.attention_operands` — the
Triton wrapper, the derived census and Prism's width estimate read it through
`launch_keys.sdpa_operand_dtypes`, the compiled and sequential engines through the compiled
DtypeEngine's twin. No caller holds a rule of its own, and no profile goes without the key.

Injections, each seen RED: `launch_keys.sdpa_operand_dtypes` keeping its own narrowest rule
(ignoring the profile) -> the widest-profile case fails; the compiled twin taking max for
"narrowest" -> the twin-equality case fails; `precision.attention_operands` removed from
volta.yml -> the every-profile case fails."""
import glob
import itertools
import os

import pytest

from neurobrix.pytorch.core.dtype import engine as CE
from nbxtensor.dtype import operands as OP   # the Triton branch's rule
from neurobrix.pytorch import torch_dtypes as PT   # the PyTorch branch's, which its DtypeEngine reads
from neurobrix.core.config.loader import vendor_file  # the device whole: engine file + library half

pytestmark = pytest.mark.usefixtures("branch_side")   # reads vendor files on a chosen side (tests/conftest.py)

_VENDORS = os.path.join(os.path.dirname(CE.__file__), "..", "..", "..", "config", "vendors")
_FLOATS = ("float16", "bfloat16", "float32", "float64")


def _profile(name):
    return vendor_file(os.path.join(_VENDORS, name))


def test_every_vendor_profile_declares_the_alignment():
    """Every ACCELERATOR's file: the host CPU's files (device_prefix cpu, config/vendors/cpu/) state only what the CPU
    path reads, and it reads no attention alignment (the key census of 2026-11-01, pinned by
    tests/unit/config/test_the_cpu_vendor_files_state_what_the_cpu_path_reads.py)."""
    files = sorted(glob.glob(os.path.join(_VENDORS, "*", "*.yml")))
    accelerators = [f for f in files if vendor_file(f).get("device_prefix") != "cpu"]
    assert len(files) - len(accelerators) == len(glob.glob(os.path.join(_VENDORS, "cpu", "*.yml")))
    assert len(accelerators) >= 27
    for f in accelerators:
        assert OP.attention_operand_alignment(vendor_file(f)) in OP.ATTENTION_OPERAND_ALIGNMENTS, f


def test_an_undeclared_or_unknown_alignment_is_refused_by_name():
    for prof in ({"architecture": "x", "precision": {}}, {"architecture": "x"},
                 {"architecture": "x", "precision": {"attention_operands": "fastest"}}):
        for eng in (OP, PT):
            with pytest.raises(ValueError, match="precision.attention_operands"):
                eng.attention_operand_alignment(prof)


def test_the_two_engines_take_the_same_decision():
    for q, k, v in itertools.product(_FLOATS, repeat=3):
        for r in (None,) + _FLOATS:
            for a in OP.ATTENTION_OPERAND_ALIGNMENTS:
                assert OP.attention_operand_dtypes(q, k, v, a, r) == PT.attention_operand_dtypes(q, k, v, a, r)
    for eng in (OP, PT):
        assert eng.attention_operand_dtypes("float16", "float16", "float32", "narrowest") == ("float16",) * 3 + (None,)
        assert eng.attention_operand_dtypes("float16", "float16", "float32", "widest") == ("float32",) * 3 + (None,)
        assert eng.attention_operand_dtypes("bfloat16", "float16", "float32", "narrowest")[0] == "bfloat16"
        with pytest.raises(ValueError, match="int64"):
            eng.attention_operand_dtypes("int64", "float16", "float16", "narrowest")


def test_the_launch_keys_read_the_profile_in_force(monkeypatch):
    from nbxtensor.ops import launch_keys as LK
    from nbxtensor.ops import _configs
    from nbxtensor.dtype.nbx_dtype import NBXDtype
    F16, F32 = NBXDtype.float16, NBXDtype.float32
    volta = _profile("nvidia/volta.yml")
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: volta)
    assert LK.sdpa_operand_dtypes(F16, F16, F32) == (F16, F16, F16, None)
    wide = dict(volta, precision=dict(volta["precision"], attention_operands="widest"))
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: wide)
    assert LK.sdpa_operand_dtypes(F16, F16, F32) == (F32, F32, F32, None)
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: {"architecture": "none"})
    with pytest.raises(ValueError, match="precision.attention_operands"):
        LK.sdpa_operand_dtypes(F16, F16, F32)
    assert LK.sdpa_operand_dtypes(F16, F16, F16) == (F16, F16, F16, None)   # agreement asks nothing


def test_the_compiled_engine_aligns_from_its_hardware_profile():
    import torch
    q, k, v = (torch.zeros(1, 2, 3, 4, dtype=d) for d in (torch.float16, torch.float16, torch.float32))
    eng = CE.DtypeEngine(torch.float16, hardware=("nvidia", "volta"))
    assert {t.dtype for t in eng.align_attention_operands(q, k, v)} == {torch.float16}
    with pytest.raises(RuntimeError, match="no hardware profile"):
        CE.DtypeEngine(torch.float16).align_attention_operands(q, k, v)
    same = CE.DtypeEngine(torch.float16).align_attention_operands(q, k, q)
    assert same[0] is q and same[2] is q
