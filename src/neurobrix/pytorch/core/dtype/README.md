# DtypeEngine (PyTorch Branch)

Sub-engine #5 (DtypeEngine, PyTorch branch): decides the compute width (`fp16`, `bf16`, `fp32`) of
each op from op classes and measured calibration records (`engine.py`). Always active; no ad-hoc
dtype conversions belong outside this sub-engine.
