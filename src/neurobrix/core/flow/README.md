# Execution Flows (Shared, Tensor-Free)

Sub-engine #13 (Flows): `FlowContext` (`base.py`), prompt placement and multi-turn conversation
formatting (`placed_prompt.py`, `conversation.py`), and shared step orchestration helpers
(`iterative_steps.py`, `shared_steps.py`, `video_start.py`). Flows wire sub-engines together
according to `topology.json` `flow.type` without re-implementing sub-engine logic.
