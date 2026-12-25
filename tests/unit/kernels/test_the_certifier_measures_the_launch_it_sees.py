"""The certifier's oracle is the oracle of the launch the autotuner sees, not of the shape the
census key names.

Measured 2026-09-26 on this rack: the census key `matmul_kernel (4194304, 512, 256, IEEE,
PROMOTE_B, fp32, fp16, fp32)` - mochi's, an output of exactly 2^31 elements - was refused by the
certifier ("every config diverges from the fp64 oracle, best 1.0") while the same wrapper on the
production path was correct at every sampled row around the boundary (relative deviation under
1e-6). The `mm` wrapper band-streams a product above `NBX_MM_MAX_OUTPUT_ELEMS` output elements
and keys every band on the whole shape's bucket; the certifier computed ONE oracle over the
whole synthesized product and cut its comparison windows on whichever band tensor the launch
carried - past the band it read memory the kernel never wrote. An instrument that compares a
band against the whole says "kernel defect" about a correct kernel.

Now the oracle is computed from the launch's own operands (`launch_oracle`, the runtime screen's
`screen_oracle._mm` brick, row-windowed on the launch's M), and a second launch of an already
certified key inside one wrapper call - the next band - runs the chosen configuration. The proof
records how many launches served the key.

Seen RED on d2285fc2 (the band door lowered so a small key streams in two bands: the certifier
refused the key), GREEN here.

    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src pytest tests/unit/kernels/test_the_certifier_measures_the_launch_it_sees.py -p no:cacheprovider
"""
from __future__ import annotations

import numpy as np
import pytest

from neurobrix.triton.kernels import autotune_certify as AC
from nbxtensor import tuning
H = tuning.autotune_harness()
F = tuning.oracles()


def test_the_launch_oracle_is_computed_from_the_launch_operands_not_the_whole(monkeypatch):
    """A band of 8 rows out of a 64-row product: the oracle covers the 8 rows the launch carries."""
    import types
    from nbxtensor import Tensor
    from nbxtensor import tuning
    matmul_kernel = tuning.autotuner("matmul")
    rng = np.random.default_rng(0)
    a = rng.standard_normal((64, 16)).astype(np.float32)
    b = rng.standard_normal((16, 32)).astype(np.float32)
    band = a[8:16]
    out = Tensor.from_numpy(np.zeros((8, 32), np.float32))
    tuner = types.SimpleNamespace(fn=matmul_kernel, base_fn=matmul_kernel.fn if hasattr(matmul_kernel, "fn") else matmul_kernel,
                                  nargs={"a_ptr": Tensor.from_numpy(np.ascontiguousarray(band)),
                                         "b_ptr": Tensor.from_numpy(b), "c_ptr": out, "M": 8, "N": 32, "K": 16})
    oracle = H.launch_oracle("matmul", tuner, {}, out)
    assert hasattr(oracle, "blocks") and [w for w, _ in oracle.blocks] == [(0, 8)], oracle.describe
    np.testing.assert_allclose(oracle.blocks[0][1], band.astype(np.float64) @ b.astype(np.float64), rtol=0, atol=1e-12)
    # a launch over the cap is windowed on ITS rows, never past them
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", 8 * 32 * 16 // 2)
    windowed = H.launch_oracle("matmul", tuner, {}, out)
    assert all(r1 <= 8 for (r0, r1), _ in windowed.blocks), windowed.describe
    # families the screen does not row-window, or whose output is not a matrix, keep the
    # synthesized oracle - read from the screen's table and the output's rank, not a name list
    assert H.launch_oracle("baddbmm", tuner, {}, out) is None
    out4 = Tensor.from_numpy(np.zeros((1, 2, 4, 4), np.float32))
    assert H.launch_oracle("matmul", tuner, {}, out4) is None


def test_a_refused_form_of_the_call_leaves_no_output_beside_the_next(monkeypatch):
    """The call is tried under one output width, then under the other: the output of the form refused is let go before
    the next is made. Kept (red before this rule), a 40960 x 151936 half product, 12.4 GB, was asked for beside the
    24.9 GB full-width output nobody would read, and a 32 GB card refused a key it holds."""
    import types
    import weakref

    class Output:
        pass

    class NextForm(Exception):
        pass
    key, made = ("half",), []
    tuner = types.SimpleNamespace(arg_names=["out"], run=None, nargs=None)

    def call(contract_half):
        if contract_half:
            assert made[0]() is None, "the refused form's output is still held"
            raise NextForm
        out = Output()
        made.append(weakref.ref(out))
        tuner.run(out)
    monkeypatch.setattr(AC, "synthesize", lambda *a, **k: (call, None, "out"))
    monkeypatch.setattr(tuning.autotune_cache(), "key_of", lambda *a: ("full",))
    monkeypatch.setattr(AC.C, "output_dtype", lambda *a: "fp16")
    with pytest.raises(NextForm):
        AC.certify_key("matmul", tuner, key, 1e-2, np.random.default_rng(0))
    assert made


def _cuda_free_bytes():
    try:
        import ctypes
        cuda = ctypes.CDLL("libcudart.so")
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        return free.value if cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0 else 0
    except OSError:
        return 0


def test_a_batched_key_with_a_bias_is_certified_by_its_synthesized_oracle(monkeypatch, tmp_path, without_matrix_unit):
    """`baddbmm` is a single-launch family: its batch-aware synthesized oracle stands. The
    guardian's finding (2026-09-26): a launch oracle for it dropped the bias (a constexpr kwarg
    the positional arguments never carry) and every biased key would have been refused."""
    pytest.importorskip("triton")
    if _cuda_free_bytes() < (1 << 30):
        pytest.skip("needs a card with 1 GB free")
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(tmp_path / "replay_cache"))
    atc = tuning.autotune_cache()
    AC._bind_hardware_profile()
    qual = "baddbmm"
    tuner = dict(atc._autotuners())[qual]
    import nbxtensor
    from nbxtensor import Tensor
    captured = {}
    saved = tuner.run
    tuner.run = lambda *a, **k: captured.setdefault("key", tuple(atc.key_of(tuner, a, k)))
    try:
        B, M, N, K = 2, 64, 32, 16
        nbxtensor.baddbmm(Tensor.from_numpy(np.ones((B, M, N), np.float32)).to("cuda"),
                          Tensor.from_numpy(np.ones((B, M, K), np.float32)).to("cuda"),
                          Tensor.from_numpy(np.ones((B, K, N), np.float32)).to("cuda"))
    finally:
        tuner.run = saved
    key = captured["key"]
    entry = AC.certify_key(qual, tuner, key, 1e-4, np.random.default_rng(5))
    proof = entry.get("proof", entry)
    assert float(proof.get("deviation", 1.0)) <= 1e-4, proof
