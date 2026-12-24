# State Engine (Shared, Tensor-Free)

Sub-engine #8 (State and conversation memory): single source of truth for state pricing
(`price.py`), residency policy (`policy.py`), loop-invariant frontiers (`invariant.py`), KV session
and tier accounting (`kv_session.py`, `kv_tier.py`, `residency_tier.py`), recurrent state specs
(`recurrent_spec.py`), and grammar constraints (`constraint.py`).

See `docs/design/state-engine.md` and `docs/design/prism_kv.md`.
