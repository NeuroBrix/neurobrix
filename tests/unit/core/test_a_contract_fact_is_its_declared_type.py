"""The contract reader returns a fact only in the type the contract declares (red line 23).

Python counts a bool as an int: `True` read where the contract declares an integer would pass as 1 and a
`do_pad: 1` where a boolean is declared would pass as true. The reader refuses both by name. A JSON number written
without a fraction is still a float where only a float is declared. Mutation (seen red): `_is_kind` letting a bool
through as an int.
"""
from __future__ import annotations

import pytest

from neurobrix.core.config.container_contract import ContractRefusal, read_fact


@pytest.mark.parametrize("value", [True, False])
def test_a_bool_is_never_an_integer(value):
    with pytest.raises(ContractRefusal, match="the contract types it int"):
        read_fact({"upscale": value}, "upscale", where="m profile.json config", kind=int)


@pytest.mark.parametrize("value", [1, 0])
def test_an_integer_is_never_a_bool(value):
    with pytest.raises(ContractRefusal, match="the contract types it bool"):
        read_fact({"do_pad": value}, "do_pad", where="m preprocessor_config.json", kind=bool)


def test_each_declared_type_reads_its_own_value():
    assert read_fact({"k": 4}, "k", where="m", kind=int) == 4
    assert read_fact({"k": True}, "k", where="m", kind=bool) is True
    assert read_fact({"k": 2}, "k", where="m", kind=float) == 2
    assert read_fact({"k": True}, "k", where="m", kind=(bool, int)) is True
