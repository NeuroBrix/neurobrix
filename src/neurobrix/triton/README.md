# Triton Engine Branch (`triton/`)

Independent `nbxtensor`-only engine branch (zero `import torch` anywhere under `triton/`).

Mirrors the PyTorch branch's sub-engines using `nbxtensor` public APIs:
- `prism/`: memory pricing, time estimation, prefill chunk selection, and placement planning (#1).
- `strategies/`: placement strategy executors (#2, #9).
- `core/runtime/`, `sequence.py`, `sequential.py`, `replay.py`, `symbols.py`: graph execution and symbolic shape resolution (#3, #4).
- `cfg/`: classifier-free and embedded guidance engine (#6).
- `dtype.py`, `range_census.py`, `census.py`: precision and range calibration (#7).
- `kv_cache.py`, `kv_host_tier.py`, `kv_session.py`, `mapped_pages.py`, `recurrent_state.py`, `session.py`: KV and recurrent state management (#8).
- `kernels/`, `fusion_store.py`, `fusion_vertical_lower.py`: fused kernels and lowering (#10).
- `generator.py`, `samplers.py`: autoregressive token generation (#11).
- `flow/`: end-to-end execution flows (#13).
- `scheduler/`, `audio_frontend.py`, `sound_tools.py`, `vision_resize.py`, `tiling_sizes.py`: domain bricks and tiling (#5, #14).
- `neurotax/`, `weight_loader.py`, `io_reader.py`: weight loading and NeuroTax translation (#15).
