# Graph Optimization Passes (Shared, Tensor-Free)

Sub-engine #10 (Optimization): load-time graph simplification passes under `passes/` gated by
`policy.py` (algebraic identity elimination, CSE, RoPE fusion, invariant frontier planning). Passes
match op patterns only, never model names, and preserve numerical equivalence.
