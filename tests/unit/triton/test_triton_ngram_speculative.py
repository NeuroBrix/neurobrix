"""CPU unit tests verifying --speculative ngram refusal on Triton branches."""
import pytest

from neurobrix.core.state.price import validate_speculative_option


def test_validate_speculative_option_refuses_ngram_on_triton():
    assert validate_speculative_option("none", execution_mode="triton") == "none"
    assert validate_speculative_option("ngram", execution_mode="compiled") == "ngram"
    for mode in ("triton", "triton-sequential", "triton_sequential"):
        with pytest.raises(ValueError, match="ZERO FALLBACK"):
            validate_speculative_option("ngram", execution_mode=mode)
    with pytest.raises(ValueError, match=r"expected one of \(\x27none\x27,\)"):
        validate_speculative_option("eagle3", execution_mode="triton")
