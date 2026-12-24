# Execution Strategies (Triton Branch)

Sub-engine #2 (Strategies) and #9 (MoE expert store, zero-Torch mirror of `pytorch/strategies/`):
executes the Prism placement plan on `nbxtensor` buffers (`single_gpu`, `layer_streaming`, `zero3`,
`lazy_sequential`, `expert_store`, `pipeline_parallel`).

Strategies execute the plan without making placement decisions. `expert_store.py` manages MoE
expert residency on device using the budget set by Prism.
