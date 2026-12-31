"""A hardware profile that states the rates the Triton expert store prices its copies ahead on, for the tests that build
the store without a detected machine (`_build_lookahead_gate` refuses a machine that states none)."""
from types import SimpleNamespace


def state_the_cards_rates(set_attribute=setattr, cards=1):
    """Make `cards` cards the active Triton profile; `set_attribute` is `monkeypatch.setattr` inside pytest."""
    from neurobrix.triton.prism import autodetect, loader
    profile = SimpleNamespace(
        devices=[SimpleNamespace(index=i, measured={"h2d_gbps": 12.0, "matmul_tflops": {}}, memory_bandwidth_gbps=900.0)
                 for i in range(cards)],
        host_measured={"host_memory_gbps": 20.0, "storage_read_gbps": 2.0}, host_memory_bandwidth_gbps=20.0)
    set_attribute(autodetect, "ACTIVE_HARDWARE_ID", "stated-by-the-test")
    set_attribute(loader, "load_profile", lambda _hardware_id: profile)
