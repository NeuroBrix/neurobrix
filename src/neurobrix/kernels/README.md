# Op Classification and Kernel Census (Shared, Tensor-Free)

Sub-engine: Kernel census - classifies ATen ops by compute and precision role
(`classification.py`) and derives kernel launch censuses (`census.py`). Actual GPU kernels live in
the external `nbxtensor` package.
