"""A generated profile's card that states this engine's runtime context but no runtime total is measured at the next
launch, as a card that states neither is.

The plans refuse such a card by name and tell the user that one launch measures and writes the two facts
(`CONTEXT_REMEDY` in each Prism's loader). The launch's completion (`engine_facts.complete_runtime_card_facts`)
skipped every card that stated its context, so the total was never measured and the refusal came back at every launch.
A profile written by the Prisms always states both; a hand-edited one can state only the context.

Red if the card is skipped (no total written, the reader never asked). A card that states both is still not asked.
No card: the runtime's answer is a stub.
"""
from neurobrix.core.config import engine_facts as E


def test_a_card_with_its_context_and_no_total_is_measured():
    asked = []

    def facts(index):
        asked.append(index)
        return {"runtime_total_mb": 32501, "runtime_context_mb": 306}
    devices = [{"index": 0, "memory_mb": 32768, "runtime_context_mb": {"compiled": 300}},
               {"index": 1, "memory_mb": 16384, "model": "other", "runtime_total_mb": 16151,
                "runtime_context_mb": {"compiled": 312}}]
    assert E.complete_runtime_card_facts(devices, facts, "compiled") == {"runtime_card_facts": [0]}
    assert asked == [0]
    assert (devices[0]["runtime_total_mb"], devices[0]["runtime_context_mb"]) == (32501, {"compiled": 306})
    assert (devices[1]["runtime_total_mb"], devices[1]["runtime_context_mb"]) == (16151, {"compiled": 312})
