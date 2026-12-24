# Kernel Launchers and Autotune Certification (Triton Branch)

Sub-engines: Fused ops and Certified tuning, Triton branch - bridges fused graph ops to
`nbxtensor` kernels and certifies per-architecture autotune settings (`autotune_certify.py`). The
GPU kernels themselves live in the `nbxtensor` library.
