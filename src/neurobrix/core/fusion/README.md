# Fusion Matching Rules (Shared, Tensor-Free)

Sub-engine #10 (Fusion): branch-neutral pattern matching for fused op sequences (residual RMSNorm,
gated activations, AdaLN modulation, gated delta rule) consumed by both `pytorch/kernels/` and
`triton/kernels/`.
