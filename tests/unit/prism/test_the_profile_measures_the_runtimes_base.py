"""The hardware profile carries what each engine's device work adds, MEASURED on the machine per engine,
and a plan's host estimate adds it to the planning process's own resident memory - or says it is
unmeasured, never a number nobody measured.

The base is not a constant of the code (the owner's rule, 2026-09-27 14:27: everything data-driven,
carried by the container and the hardware profiles). On this rack, from the planning state (the CLI
imported, 33 MB), the compiled engine adds about 800 MB (torch, a CUDA context, cuBLAS, cuDNN, SDPA) and
the Triton engine about 360 MB (a kernel compiled and launched). Before this branch the profile has no
`runtime_base_mb` and autodetect measures nothing: these fail. Since the ruling of 22/11/2026 17:43 (line 3) each
engine's base is measured by its own child at that engine's first launch (`_measure_runtime_base_mb(engine)`).
"""
from neurobrix.pytorch.prism import autodetect as A
from neurobrix.pytorch.prism.cpu_config import CPUConfig


def test_both_engines_are_measured_here(needs_device):     # the Triton engine's base is a kernel launched on a card
    from neurobrix.triton.prism import autodetect as T      # each branch measures its own engine
    base = {e: side._measure_runtime_base_mb(e) for side in (A, T) for e in side._BASE_PROBES}
    assert set(base) == {"compiled", "triton"} and all(isinstance(v, int) and v > 0 for v in base.values())


def test_the_compiled_probe_works_on_the_device_torch_drives():
    """The probe launches its GEMM, convolution and attention on CUDA or on Metal: asked of CUDA alone, a Mac's base was
    its imports (162 MB kept for 289 MB with the device's work, M4 Pro, 2026-12-22)."""
    import torch
    ran = []

    class _Seen(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            ran.append((getattr(func, "__name__", str(func)), str((kwargs or {}).get("device"))))
            return func(*args, **(kwargs or {}))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    with _Seen():
        exec(A._BASE_PROBES["compiled"], {})
    assert {d for name, d in ran if name == "ones"} == ({device} if device else set())
    work = {"matmul", "__matmul__", "conv2d", "scaled_dot_product_attention"} & {name for name, _ in ran}
    assert len(work) == (3 if device else 0), work


def test_the_profile_carries_it_and_an_old_profile_reads_as_unmeasured():
    cpu = {"model": "x", "cores": 1, "threads": 1, "ram_mb": 1024, "architecture": "x86_64"}
    assert CPUConfig.from_yaml_dict(cpu).runtime_base_mb == {}
    assert CPUConfig.from_yaml_dict({**cpu, "runtime_base_mb": {"compiled": 690, "triton": 226}}).runtime_base_mb == {
        "compiled": 690, "triton": 226}


def test_the_solver_prices_the_profiles_base():
    src = (A.__file__.replace("autodetect.py", "solver.py"))
    text = open(src).read()
    assert 'getattr(profile.cpu, "runtime_base_mb", None)' in text and "host_footprint(*_args, **_kw, load_workers=k)" in text


def test_a_probe_started_by_a_large_process_measures_itself_not_its_parent():
    # Linux carries ru_maxrss across fork and exec: under a 2.4 GB test process every probe read its
    # parent's size at both ends and the base came out 0 (2026-09-27). The kernel's per-image counters
    # (VmRSS / VmHWM) start fresh at exec; this holds 1.5 GB and asks for a positive base below it.
    from neurobrix.pytorch.prism import host_footprint as H
    held = bytearray(1536 << 20)
    for i in range(0, len(held), 4096):
        held[i] = 1
    base = {e: A._measure_runtime_base_mb(e) for e in A._BASE_PROBES}
    assert all(v is not None and 0 < v < 1536 for v in base.values()), base
    assert H.process_footprint_now() >= 1536 << 20
