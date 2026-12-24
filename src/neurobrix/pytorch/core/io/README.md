# Weight Loading and Storage I/O (PyTorch Branch)

Sub-engine #15 (Weights, PyTorch branch): reads safetensors weight shards into device or host
memory according to the Prism plan. The Triton mirror is `src/neurobrix/triton/weight_loader.py`.
