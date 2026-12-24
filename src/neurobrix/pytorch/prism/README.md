# Prism Planner (PyTorch Branch)

Sub-engine: Prism - reads component graphs, weight sizes, request shapes, and the active
hardware profile to price peak memory, group fitting placement strategies by physical rank
(`STRATEGY_RANK`), and select the lowest estimated runtime within the winning rank (`single_gpu`,
`pipeline_parallel`, `op_level_tiling`, `layer_streaming`, `zero3`, `expert_store`, or CPU
fallback).

Key files: `solver.py`, `profiler.py`, `work.py`, `time_estimate.py`, `flow_bindings.py`,
`prefill_chunk.py`, `chunked_region.py`, `layer_partition.py`, `quant_price.py`.

No other sub-engine chooses placement, tile sizes, or memory reserves; they query Prism.
