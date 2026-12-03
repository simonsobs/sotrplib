import pickle
import warnings

import pytest
from astropy import units as u

from sotrplib.flags import BlindSearchFlag, ForcedPhotometryFlag, MapFlag
from sotrplib.sources.sources import MeasuredSource


def _source(**kwargs) -> MeasuredSource:
    return MeasuredSource(ra=10.0 * u.deg, dec=-5.0 * u.deg, **kwargs)


def test_fit_failed_from_forced_flags_only():
    source = _source()
    assert not source.fit_failed
    source.add_flag(ForcedPhotometryFlag(code="wide_fit"))
    assert not source.fit_failed
    source.add_flag(BlindSearchFlag(code="failed_cuts"))
    source.add_flag(MapFlag(code="no_hits"))
    assert not source.fit_failed
    source.add_flag(ForcedPhotometryFlag(code="outside_map"))
    assert source.fit_failed


def test_add_flag_ignores_duplicate():
    source = _source()
    source.add_flag(ForcedPhotometryFlag(code="wide_fit"))
    source.add_flag(ForcedPhotometryFlag(code="wide_fit"))
    assert len(source.flags) == 1
    assert source.has_flag("forced.wide_fit")


def test_deprecated_fit_failed_argument():
    with pytest.warns(DeprecationWarning):
        source = _source(fit_failed=True, fit_failure_reason="old reason")
    assert source.fit_failed
    assert source.flags == [
        ForcedPhotometryFlag(code="fit_failed", detail="old reason")
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not _source(fit_failed=False).fit_failed


def test_dump_round_trip_keeps_flags_without_warning():
    source = _source(flags=["forced.nearby_source", "forced.poor_fit"])
    data = source.model_dump()
    assert data["fit_failed"] is True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = MeasuredSource.model_validate(data)
        copy = source.model_copy(deep=True)
    assert again.flags == source.flags
    assert copy.fit_failed


def test_pickle_round_trip():
    source = _source(flags=[ForcedPhotometryFlag(code="fit_failed", detail="x")])
    again = pickle.loads(pickle.dumps(source))
    assert again.flags == source.flags
    assert again.fit_failed
