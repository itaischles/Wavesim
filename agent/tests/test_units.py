import math

import pytest

from wavesim_agent_mcp import units as U


def test_table_matches_workbench_spec():
    expected = ("m mm um nm cm Hz kHz MHz GHz THz mHz s ms us ns ps fs S/m ohm kohm Mohm mohm "
                "F mF uF nF pF fF H mH uH nH pH V mV kV A mA uA deg rad -").split()
    assert list(U.UNITS) == expected
    assert set(U.STORAGE_UNIT) == set(U.DIMENSIONS)
    for unit, (dim, _f) in U.UNITS.items():
        assert dim in U.STORAGE_UNIT


def test_case_sensitive_frequency():
    assert U.to_si(1, "MHz") == 1e6
    assert U.to_si(1, "mHz") == 1e-3
    with pytest.raises(U.UnitError):
        U.to_si(1, "Mhz")


def test_to_storage():
    assert U.to_storage(3, "mm") == pytest.approx(3.0)
    assert U.to_storage(1, "m") == pytest.approx(1000.0)
    assert U.to_storage(2.4, "GHz") == pytest.approx(2.4e9)
    assert U.to_storage(math.pi, "rad") == pytest.approx(180.0)
    assert U.to_storage(5, "kohm") == pytest.approx(5000.0)
    with pytest.raises(U.UnitError):
        U.to_storage(1, "mm", "frequency")


def test_dimension_algebra():
    length = U.dim_vector("length")
    assert U.dimension_name(U.dim_div(length, length)) == "dimensionless"
    assert U.dimension_name(U.dim_mul(length, length)) == "m^2"
    one_over_time = U.dim_div({}, U.dim_vector("time"))
    assert U.dimension_name(one_over_time) == "frequency"
    # V / A = ohm ; 1/(ohm*m) = S/m ; ohm*F = s ; H/ohm = s
    assert U.dimension_name(U.dim_div(U.dim_vector("voltage"), U.dim_vector("current"))) \
        == "resistance"
    cond = U.dim_div({}, U.dim_mul(U.dim_vector("resistance"), length))
    assert U.dimension_name(cond) == "conductivity"
    assert U.dimension_name(U.dim_mul(U.dim_vector("resistance"),
                                      U.dim_vector("capacitance"))) == "time"
    assert U.dimension_name(U.dim_div(U.dim_vector("inductance"),
                                      U.dim_vector("resistance"))) == "time"


def test_unknown_unit_message_suggests_case_variants():
    msg = U.unknown_unit_message("Mhz")
    assert "case-sensitive" in msg and "'MHz'" in msg and "'mHz'" in msg
