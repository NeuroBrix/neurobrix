# Classifier-Free Guidance Engine (Triton Branch)

Sub-engine #6 (CFG engine, Triton zero-Torch mirror of `pytorch/core/cfg/`): combines guidance
branches on `nbxtensor` buffers (`engine.py`) using the same container-declared guidance rules and
`core/cfg_steps.py`.
