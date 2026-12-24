# Classifier-Free Guidance Engine (PyTorch Branch)

Sub-engine #6 (CFG engine, PyTorch branch): combines conditional, unconditional, negative, and
image-guided passes (`engine.py`) according to container-declared `guidance_mode`, `cfg_formula`,
and `guidance_schedule`, sharing step helpers with `core/cfg_steps.py` and
`core/guidance_cascade.py`.
