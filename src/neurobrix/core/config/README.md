# Container Contract Reader (Shared, Tensor-Free)

Sub-engine #12 (Container contract): strict config reader (`container_contract.py`: `read_fact`,
`component_config`, `ContractRefusal`). Every missing or malformed required key raises an explicit
error naming the key; no silent defaults are permitted.
