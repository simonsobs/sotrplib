import pytest
from pydantic import BaseModel, ValidationError

from sotrplib.flags import (
    FLAG_CLASSES,
    AnyFlag,
    BlindSearchFlag,
    ForcedPhotometryFlag,
    MapFlag,
    Severity,
    all_definitions,
    is_bad,
    max_severity,
    parse_flag,
)


def test_stages_are_unique():
    stages = [c.model_fields["stage"].default for c in FLAG_CLASSES]
    assert len(stages) == len(set(stages))


def test_severity_and_description_from_definitions():
    flag = ForcedPhotometryFlag(code="fit_failed", detail="lmfit: max nfev")
    assert flag.severity == Severity.BAD
    assert flag.description
    assert str(flag) == "forced.fit_failed"


def test_unknown_code_raises():
    with pytest.raises(ValidationError):
        MapFlag(code="not_a_flag")
    with pytest.raises(ValidationError):
        MapFlag(code="fit_failed")


def test_flag_is_frozen_and_hashable():
    flag = MapFlag(code="no_hits")
    with pytest.raises(ValidationError):
        flag.code = "no_time_map"
    assert flag in {MapFlag(code="no_hits")}


def test_parse_flag():
    assert parse_flag("map.no_hits") == MapFlag(code="no_hits")
    assert parse_flag("blind.failed_cuts", detail="fwhm").detail == "fwhm"
    with pytest.raises(ValueError):
        parse_flag("nope.no_hits")
    with pytest.raises(ValueError):
        parse_flag("forced.not_a_flag")


def test_severity_helpers():
    assert max_severity([]) is None
    wide = ForcedPhotometryFlag(code="wide_fit")
    assert not is_bad([wide, MapFlag(code="single_map_coadd")])
    assert is_bad([wide, ForcedPhotometryFlag(code="outside_map")])


def test_pydantic_round_trip():
    class Model(BaseModel):
        flags: list[AnyFlag] = []

    m = Model(
        flags=[
            "forced.wide_fit",
            MapFlag(code="no_time_map"),
            {"stage": "blind", "code": "failed_cuts", "detail": "fwhm"},
        ]
    )
    assert m.flags == [
        ForcedPhotometryFlag(code="wide_fit"),
        MapFlag(code="no_time_map"),
        BlindSearchFlag(code="failed_cuts", detail="fwhm"),
    ]
    assert m.model_dump()["flags"][2] == {
        "stage": "blind",
        "code": "failed_cuts",
        "detail": "fwhm",
        "severity": Severity.BAD,
    }
    assert Model.model_validate_json(m.model_dump_json()) == m
    assert [str(f) for f in m.flags] == [
        "forced.wide_fit",
        "map.no_time_map",
        "blind.failed_cuts",
    ]


def test_all_definitions():
    defs = all_definitions()
    assert defs["forced.fit_failed"][0] == "BAD"
    assert len(defs) == sum(len(c.definitions) for c in FLAG_CLASSES)


def test_flag_filter():
    from sotrplib.flags import FlagFilter

    wide = ForcedPhotometryFlag(code="wide_fit")
    bad = ForcedPhotometryFlag(code="outside_map")
    assert FlagFilter().keep([wide, bad])
    assert FlagFilter(exclude_severity="warning").keep(
        [MapFlag(code="single_map_coadd")]
    )
    assert not FlagFilter(exclude_severity="WARNING").keep([wide])
    assert FlagFilter(exclude_severity=Severity.BAD).keep([wide])
    assert not FlagFilter(exclude_severity=Severity.BAD).keep([wide, bad])
    assert not FlagFilter(exclude_flags=["forced.wide_fit"]).keep([wide])
    with pytest.raises(ValidationError):
        FlagFilter(exclude_flags=["forced.not_a_flag"])


def test_flag_bits():
    from sotrplib.flags import FLAG_BITS, flag_mask, flags_from_mask
    from sotrplib.flags.bits import _check_bits

    ## each BAD flag has a bit
    expected = {v for v, (sev, _) in all_definitions().items() if sev == "BAD"}
    assert set(FLAG_BITS) == expected

    flags = [
        ForcedPhotometryFlag(code="poor_fit", detail="x"),
        MapFlag(code="no_hits"),
        ForcedPhotometryFlag(code="wide_fit"),  # WARNING: no bit
        MapFlag(code="single_map_coadd"),  # INFO: no bit
    ]
    mask = flag_mask(flags)
    assert mask == (1 << FLAG_BITS["forced.poor_fit"]) | (1 << FLAG_BITS["map.no_hits"])
    assert flags_from_mask(mask) == ["map.no_hits", "forced.poor_fit"]
    assert flag_mask([]) == 0
    assert flag_mask(flags) < 2**32

    with pytest.raises(ValueError):
        _check_bits({"map.no_hits": 0, "map.no_time_map": 0})
    with pytest.raises(ValueError):
        _check_bits({"map.no_hits": 32})
    with pytest.raises(ValueError):
        _check_bits({"map.single_map_coadd": 10})
    with pytest.raises(ValueError):
        _check_bits({"forced.wide_fit": 21})
    with pytest.raises(ValueError):
        _check_bits({"map.no_hits": 5}, retired=frozenset({5}))
    with pytest.raises(ValueError):
        _check_bits({"map.not_a_flag": 10})
