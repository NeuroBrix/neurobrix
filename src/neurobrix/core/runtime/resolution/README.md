# Input, Variable, and Conditioning Resolution (Shared, Tensor-Free)

Sub-engine #12 (Resolution): binds graph inputs from topology connections and flow-staged values
(`input_resolver.py`), evaluates `variables.json` (`variable_resolver.py`), and validates declared
latent packing and conditioning specs (`packed_latent_spec.py`, `guidance_conditioning_spec.py`,
`i2v_spec.py`).
