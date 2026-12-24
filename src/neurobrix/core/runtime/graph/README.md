# Graph Helpers and MoE Fusion (Shared, Tensor-Free)

Sub-engines: Graph helpers and MoE fusion - pure-Python graph transformations and state
descriptors shared by both compute branches.

Key files:
- `moe_fusion.py` and `moe_choice_fusion.py`: detects routed expert blocks and choice-score routers
  and rewrites them into fused MoE ops (standard library only).
- `recurrent_state.py`: recurrent-state graph descriptors.
