# Graph Optimization Passes (Shared, Tensor-Free)

Sub-engine: Optimization - load-time graph simplification passes under `passes/` gated by
`policy.py` (algebraic identity elimination, CSE, RoPE fusion, invariant frontier planning). Passes
match op patterns only, never model names, and preserve numerical equivalence.

The exact passes (`const_fold`, `algebraic`, `cse`) run at every compile, on both branches;
`repeated_ops.py` applies the last two together and tells Prism what they rename and hold.
