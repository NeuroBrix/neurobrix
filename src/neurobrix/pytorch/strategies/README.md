# Execution Strategies (PyTorch Branch)

Sub-engine #2 (Strategies) and #9 (MoE expert store): executes the placement plan chosen by Prism
(`single_gpu`, `layer_streaming`, `zero3`, `lazy_sequential`, `expert_store`, `pipeline_parallel`,
`component_placement`, `block_scatter`, `weight_sharding`).

Strategies do not choose placement or memory budgets; they carry out Prism decisions.
`expert_store.py` keeps only active Mixture-of-Experts weights resident on the accelerator within
the store size fixed by Prism.
