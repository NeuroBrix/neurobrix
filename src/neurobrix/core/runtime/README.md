# Core Graph Runtime (Shared, Tensor-Free)

Sub-engine #3 (Executor shell) and #4 (Symbolic shapes): tensor-free graph execution machinery
shared by both compute branches.

Key files:
- `graph_executor.py`: branch-neutral graph executor entry point.
- `loader.py`: opens a validated `.nbx` cache into a `RuntimePackage`.
- `symbols.py` and `symexpr.py`: symbolic dimension binding and integer expression evaluation.
- `op_arguments.py`: strict ATen schema argument reader (zero silent defaults).
- `liveness.py`: buffer liveness and view-storage accounting.
- `request_options.py` and `capabilities.py`: request option validation and model capability reporting.
- `expert_residency.py` and `expert_files.py`: shared MoE expert residency accounting.
