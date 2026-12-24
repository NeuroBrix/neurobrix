# Core Fusion Coordinator (`core/fusion/`)

Sub-engine #10 (Optimizer and fusions) - pure-Python coordinator, no tensors.

- `engine.py`: `FusionEngine` runs the lowered horizontal and vertical fusion passes from `core/optim/passes/` (`fusion_horizontal.py`, `fusion_vertical.py`) and is invoked by `core/runtime/graph_executor.py`.
- `registry.py`: `FusionPassRegistry` checks policy and environment gates against `core/optim/policy.py` (`PASS_REGISTRY`).

Note: AdaLN pattern matching lives in `core/optim/adaln_match.py`, and gated delta rule fusion lives in `core/runtime/graph/gated_delta_rule_fusion.py`.
