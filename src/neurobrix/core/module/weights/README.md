# Core Weight Helpers (`core/module/weights/`)

Sub-engine #15 (Weights and NeuroTax) - pure-Python user LoRA weight helpers shared by both branches.

- `user_lora.py`: loading safetensors LoRA files without Torch, parsing `--lora-path` / `--lora-scale`, resolving target deltas, non-destructively applying and restoring weight dictionaries with atomic rollback on shape mismatch, and invalidating cached strategy weight bindings.
