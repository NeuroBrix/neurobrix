# Prism Time Score

## §1 Measured Hardware Facts

Prism estimates plan runtime from measured hardware facts (`tools/profile_facts.py`, recorded with their sources in `config/hardware/*.yml`, `config/vendors/<vendor>/<arch>.yml`, or probed at startup):
- Device compute throughput (`matmul_flops` per compute dtype), device memory bandwidth (`memory_bps`), host-to-device bandwidth (`h2d_bps`, `h2d_pageable_bps`), loader rates (`weight_load_gbps`), and decode GEMV bandwidth (`gemv_gbps`).
- Host compute throughput (`matmul_flops`), host memory bandwidth (`memory_bps`), storage read rate (`storage_bps`), and streamed reload rates (`weight_reload_gbps`, `host_slab_gbps`).
- Inter-device link bandwidth (`link_seconds` in `time_estimate.py`), read from `interconnect` or `pcie_fallback` on the **hardware profile** (`config/hardware/*.yml` or detected hardware facts), never from vendor architecture files.

## §2 Work Extraction

`pytorch/prism/work.py` and `triton/prism/work.py` read each component's FLOPs, weight bytes, activation bytes, and output bytes directly from its symbolic graph at the request's resolved shapes.

## §3 Combining Time Terms and Missing Facts

`plan_seconds` (`pytorch/prism/time_estimate.py` and `triton/prism/time_estimate.py`) combines three terms:
1. **Compute (roofline)**: per use, `max(flops / matmul_throughput, (weight + activation bytes) / memory_bandwidth)` on the assigned device or host.
2. **Weight movement**: weights loaded once over the host link for resident strategies, once per phase for lazy strategies, every use over the host link for streaming strategies (`zero3`, `layer_streaming`), or every use from storage for `cpu_streaming`.
3. **Inter-device links**: `link_seconds` adds the bytes crossing each inter-device boundary divided by the hardware profile's measured link bandwidth.

Any required fact absent from the profile raises `MissingFact` by name (never substituted with an invented default).

## §4 Plan Ranking and Reporting

Candidate plans that fit the memory budget are ordered by estimated runtime (`in_time_order`), selecting the fastest fitting plan. The chosen plan records its estimated seconds and per-candidate estimates via `said_of_the_times`.
