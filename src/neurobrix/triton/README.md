# Triton Engine Branch (`triton/`)

Independent `nbxtensor`-only engine branch (zero `import torch` anywhere under `triton/`).

Mirrors the PyTorch branch's sub-engines using `nbxtensor` public APIs:
- `prism/`: memory pricing, time estimation, prefill chunk selection, and placement planning.
- `strategies/`: placement strategy executors.
- `core/runtime/`, `sequence.py`, `sequential.py`, `replay.py`, `symbols.py`: graph execution and symbolic shape resolution.
- `cfg/`: classifier-free and embedded guidance engine.
- `dtype.py`, `range_census.py`, `census.py`: precision and range calibration.
- `kv_cache.py`, `kv_host_tier.py`, `kv_session.py`, `mapped_pages.py`, `recurrent_state.py`, `session.py`: KV and recurrent state management.
- `kernels/`, `fusion_store.py`, `fusion_vertical_lower.py`: fused kernels and lowering.
- `generator.py`, `samplers.py`: autoregressive token generation.
- `flow/`: end-to-end execution flows.
- `scheduler/`, `audio_frontend.py`, `sound_tools.py`, `vision_resize.py`, `tiling_sizes.py`: domain bricks and tiling.
- `neurotax/`, `weight_loader.py`, `io_reader.py`: weight loading and NeuroTax translation.
