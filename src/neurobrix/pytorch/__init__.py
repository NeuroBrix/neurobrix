"""THE PyTorch branch of the engine (owner 23/11/2026, orders row 248; RED_LINES.md lines 16-22): every brick the
PyTorch engines (`--compiled`, `--sequential`) pass through lives here, under the same name as its Triton twin in
`neurobrix/triton/`. The two branches share no code; deleting this directory leaves the Triton branch whole."""


def dtype_rules():
    """This branch's dtype rules (`pytorch/torch_dtypes`), loaded at first use: the planner imports without torch."""
    from neurobrix.pytorch import torch_dtypes
    return torch_dtypes
