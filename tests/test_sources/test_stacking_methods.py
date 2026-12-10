"""
Unit tests for the stacking methods and time binning in sotrplib.sources.stacking.

These tests build stamps in memory and do not need the map database.
"""

import datetime
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import structlog
from astropy import units as u
from pixell import enmap
from structlog.testing import capture_logs

from sotrplib.sources.stacking import (
    InverseVarianceStacking,
    LinearBinning,
    LogBinning,
    MeanStacking,
    StackedStamp,
    Stacker,
    Stamps,
    clean_stamps,
)

UTC = datetime.timezone.utc
T0 = datetime.datetime(2026, 1, 1, tzinfo=UTC)
DAY = datetime.timedelta(days=1)


def day(x: float) -> datetime.datetime:
    """The time ``x`` days after T0."""
    return T0 + x * DAY


# A single bin wide enough to hold every stamp made by make_stamps.
ONE_BIN = LinearBinning(start=day(-1), end=day(1000), step=2000 * DAY)


@pytest.fixture(autouse=True)
def debug_logging():
    """
    Several tests check debug-level log events. Other modules (e.g. the CLIs)
    configure structlog at INFO when imported, which turns debug calls into
    no-ops for the rest of the session, so set DEBUG here and restore after.
    """
    old_config = structlog.get_config()
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.DEBUG)
    )
    yield
    structlog.configure(**old_config)


@pytest.fixture
def geometry():
    return enmap.geometry(pos=[[-0.01, -0.01], [0.01, 0.01]], res=0.001)


def make_stamps(geometry, fluxes, ivars, times=None) -> Stamps:
    """Stamps with a constant value per stamp, one day apart by default."""
    shape, wcs = geometry
    if times is None:
        times = [day(i) for i in range(len(fluxes))]
    return Stamps(
        flux_stamps=[enmap.full(shape, wcs, f) for f in fluxes],
        ivar_stamps=[enmap.full(shape, wcs, w) for w in ivars],
        times=list(times),
    )


def events(logs, name):
    return [e for e in logs if e["event"] == name]


def edges_in_days(binning) -> np.ndarray:
    return (binning.edges() - T0.timestamp()) / DAY.total_seconds()


# clean_stamps


def test_clean_stamps_keeps_good_stamps(geometry):
    stamps = make_stamps(geometry, fluxes=[1.0, 2.0, 3.0], ivars=[1.0, 1.0, 1.0])

    cleaned = clean_stamps(stamps)

    assert len(cleaned.flux_stamps) == 3
    assert len(cleaned.ivar_stamps) == 3
    assert cleaned.times == [day(0), day(1), day(2)]


@pytest.mark.parametrize(
    "array, value",
    [
        ("flux", np.nan),
        ("flux", np.inf),
        ("ivar", np.nan),
        ("ivar", 0.0),
        ("ivar", -1.0),
    ],
)
def test_clean_stamps_drops_stamp_with_one_bad_pixel(geometry, array, value):
    stamps = make_stamps(geometry, fluxes=[1.0, 2.0, 3.0], ivars=[1.0, 1.0, 1.0])
    target = stamps.flux_stamps if array == "flux" else stamps.ivar_stamps
    target[1][3, 4] = value

    with capture_logs() as logs:
        cleaned = clean_stamps(stamps)

    assert len(cleaned.flux_stamps) == 2
    assert cleaned.times == [day(0), day(2)]
    (summary,) = events(logs, "clean_stamps.summary")
    assert summary["n_input"] == 3
    assert summary["n_kept"] == 2
    assert summary["n_bad_pixels"] == 1
    assert summary["n_bad_time"] == 0


def test_clean_stamps_drops_missing_time(geometry):
    # Stacker.stamp stores NaN when the time map has no finite value at the source.
    stamps = make_stamps(
        geometry, fluxes=[1.0, 2.0], ivars=[1.0, 1.0], times=[np.nan, day(5)]
    )

    with capture_logs() as logs:
        cleaned = clean_stamps(stamps)

    assert cleaned.times == [day(5)]
    (summary,) = events(logs, "clean_stamps.summary")
    assert summary["n_bad_time"] == 1
    assert summary["n_bad_pixels"] == 0


def test_clean_stamps_does_not_modify_input(geometry):
    stamps = make_stamps(geometry, fluxes=[1.0, 2.0], ivars=[1.0, 0.0])

    clean_stamps(stamps)

    assert len(stamps.flux_stamps) == 2
    assert len(stamps.ivar_stamps) == 2


def test_clean_stamps_warns_when_nothing_is_left(geometry):
    stamps = make_stamps(geometry, fluxes=[np.nan, np.nan], ivars=[1.0, 1.0])

    with capture_logs() as logs:
        cleaned = clean_stamps(stamps)

    assert cleaned.flux_stamps == []
    (warning,) = events(logs, "clean_stamps.no_usable_stamps")
    assert warning["log_level"] == "warning"
    assert warning["n_input"] == 2


def test_clean_stamps_empty_input_does_not_warn(geometry):
    with capture_logs() as logs:
        cleaned = clean_stamps(Stamps([], [], []))

    assert cleaned.flux_stamps == []
    assert events(logs, "clean_stamps.no_usable_stamps") == []


# Stamps.get_items


def test_get_items_selects_aligned_entries(geometry):
    stamps = make_stamps(geometry, fluxes=[1.0, 2.0, 3.0], ivars=[4.0, 5.0, 6.0])

    subset = stamps.get_items([0, 2])

    assert [float(f[0, 0]) for f in subset.flux_stamps] == [1.0, 3.0]
    assert [float(w[0, 0]) for w in subset.ivar_stamps] == [4.0, 6.0]
    assert subset.times == [day(0), day(2)]


# LinearBinning


def test_linear_binning_edges():
    binning = LinearBinning(start=day(0), end=day(9), step=3 * DAY)

    np.testing.assert_allclose(edges_in_days(binning), [0, 3, 6, 9])


def test_linear_binning_last_bin_is_short():
    binning = LinearBinning(start=day(0), end=day(10), step=3 * DAY)

    np.testing.assert_allclose(edges_in_days(binning), [0, 3, 6, 9, 10])


def test_linear_binning_step_longer_than_range_gives_one_bin():
    binning = LinearBinning(start=day(0), end=day(2), step=5 * DAY)

    np.testing.assert_allclose(edges_in_days(binning), [0, 2])


@pytest.mark.parametrize(
    "start, end, step",
    [
        (day(1), day(1), DAY),  # start == end
        (day(2), day(1), DAY),  # start after end
        (day(0), day(1), 0 * DAY),  # zero step
        (day(0), day(1), -DAY),  # negative step
    ],
)
def test_linear_binning_rejects_bad_parameters(start, end, step):
    with pytest.raises(ValueError):
        LinearBinning(start=start, end=end, step=step)


# LogBinning


def test_log_binning_edges():
    binning = LogBinning(start=day(0), end=day(30), first=2 * DAY, base=2)

    # Widths 2, 4, 8, 16.
    np.testing.assert_allclose(edges_in_days(binning), [0, 2, 6, 14, 30])


def test_log_binning_last_bin_is_truncated():
    binning = LogBinning(start=day(0), end=day(20), first=2 * DAY, base=2)

    np.testing.assert_allclose(edges_in_days(binning), [0, 2, 6, 14, 20])


def test_log_binning_other_base():
    binning = LogBinning(start=day(0), end=day(13), first=DAY, base=3)

    # Widths 1, 3, 9.
    np.testing.assert_allclose(edges_in_days(binning), [0, 1, 4, 13])


def test_log_binning_default_first_is_base_days():
    binning = LogBinning(start=day(0), end=day(12), base=3)

    assert binning.first == 3 * DAY
    np.testing.assert_allclose(edges_in_days(binning), [0, 3, 12])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(start=day(1), end=day(1)),  # start == end
        dict(start=day(2), end=day(1)),  # start after end
        dict(start=day(0), end=day(10), first=0 * DAY),  # zero first width
        dict(start=day(0), end=day(10), first=-DAY),  # negative first width
        dict(start=day(0), end=day(10), base=1),  # bins would not grow
        dict(start=day(0), end=day(10), base=0),
    ],
)
def test_log_binning_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        LogBinning(**kwargs)


# Time zone handling, shared by both binnings

BINNINGS = [
    lambda start, end: LinearBinning(start=start, end=end, step=3 * DAY),
    lambda start, end: LogBinning(start=start, end=end, first=DAY),
]
all_binnings = pytest.mark.parametrize("make_binning", BINNINGS, ids=["linear", "log"])


@all_binnings
def test_binning_treats_naive_datetimes_as_utc(make_binning):
    aware = make_binning(day(0), day(10))
    naive = make_binning(day(0).replace(tzinfo=None), day(10).replace(tzinfo=None))

    np.testing.assert_array_equal(naive.edges(), aware.edges())
    assert naive.start.tzinfo is not None


@all_binnings
def test_binning_keeps_instant_of_non_utc_datetimes(make_binning):
    plus_five = datetime.timezone(datetime.timedelta(hours=5))
    utc = make_binning(day(0), day(10))
    shifted = make_binning(day(0).astimezone(plus_five), day(10).astimezone(plus_five))

    np.testing.assert_array_equal(shifted.edges(), utc.edges())


def test_binning_has_no_spurious_bins_from_rounding():
    # With sub-second start times, float arithmetic on timestamps used to add
    # a near-zero-width extra bin at the end about half the time.
    rng = np.random.default_rng(0)
    for _ in range(500):
        start = day(rng.uniform(0, 1000))
        width = rng.uniform(1e-3, 10) * DAY

        linear = LinearBinning(start=start, end=start + width, step=width)
        log = LogBinning(start=start, end=start + 7 * width, first=width, base=2)

        assert len(linear.edges()) == 2  # one bin
        assert len(log.edges()) == 4  # widths 1, 2, 4


@all_binnings
def test_binning_accepts_mixed_naive_and_aware(make_binning):
    mixed = make_binning(day(0).replace(tzinfo=None), day(10))

    np.testing.assert_array_equal(mixed.edges(), make_binning(day(0), day(10)).edges())


# Behaviour every stacking method must have

ALL_METHODS = [MeanStacking, InverseVarianceStacking]
all_methods = pytest.mark.parametrize("method_cls", ALL_METHODS)


@all_methods
def test_stack_constant_stamps(geometry, method_cls):
    n, f, w = 5, 2.0, 4.0
    stamps = make_stamps(geometry, fluxes=[f] * n, ivars=[w] * n)

    result = method_cls().stack(stamps, ONE_BIN)

    assert len(result) == 1
    (stacked,) = result
    assert isinstance(stacked, StackedStamp)
    assert stacked.flux.shape == geometry[0]
    assert stacked.n_stamps == n
    np.testing.assert_allclose(stacked.flux, f)
    # Equal noise: stacking N stamps gives N times the ivar of one stamp.
    np.testing.assert_allclose(stacked.ivar, n * w)


@all_methods
def test_stack_keeps_wcs(geometry, method_cls):
    shape, wcs = geometry
    stamps = make_stamps(geometry, fluxes=[1.0, 1.0], ivars=[1.0, 1.0])

    (stacked,) = method_cls().stack(stamps, ONE_BIN)

    assert isinstance(stacked.flux, enmap.ndmap)
    assert isinstance(stacked.ivar, enmap.ndmap)
    assert stacked.flux.shape == shape
    assert stacked.flux.wcs.wcs.compare(wcs.wcs)
    assert stacked.ivar.wcs.wcs.compare(wcs.wcs)


@all_methods
def test_stack_skips_bad_stamp(geometry, method_cls):
    n, f, w = 5, 2.0, 4.0
    stamps = make_stamps(geometry, fluxes=[f] * n, ivars=[w] * n)
    stamps.ivar_stamps[2][3, 3] = np.nan
    stamps.flux_stamps[2][:] = 1000.0  # Would change the result if it were used.

    with capture_logs() as logs:
        (stacked,) = method_cls().stack(stamps, ONE_BIN)

    np.testing.assert_allclose(stacked.flux, f)
    np.testing.assert_allclose(stacked.ivar, (n - 1) * w)
    assert stacked.n_stamps == n - 1
    (summary,) = events(logs, "StackingMethod.stack.stacked")
    assert summary["n_stamps"] == n - 1
    assert summary["method"] == method_cls.__name__


@all_methods
def test_stack_empty_input_returns_empty(geometry, method_cls):
    with capture_logs() as logs:
        result = method_cls().stack(Stamps([], [], []), ONE_BIN)

    assert result == []
    assert len(events(logs, "StackingMethod.stack.no_stamps")) == 1


@all_methods
def test_stack_all_bad_gives_empty_bins(geometry, method_cls):
    shape, wcs = geometry
    stamps = make_stamps(geometry, fluxes=[1.0, 1.0], ivars=[0.0, 0.0])
    binning = LinearBinning(start=day(0), end=day(4), step=2 * DAY)

    with capture_logs() as logs:
        result = method_cls().stack(stamps, binning)

    # Still one entry per bin, so sources stay aligned.
    assert len(result) == 2
    for stacked in result:
        assert stacked.n_stamps == 0
        assert np.all(np.isnan(stacked.flux))
        assert np.all(stacked.ivar == 0)
        assert stacked.flux.shape == shape
        assert stacked.flux.wcs.wcs.compare(wcs.wcs)
    assert len(events(logs, "clean_stamps.no_usable_stamps")) == 1


# Time binning in StackingMethod.stack


@all_methods
def test_stack_assigns_stamps_to_bins(geometry, method_cls):
    # Bins [0, 3), [3, 6), [6, 9) days.
    binning = LinearBinning(start=day(0), end=day(9), step=3 * DAY)
    stamps = make_stamps(
        geometry,
        fluxes=[1.0, 3.0, 10.0, 20.0, 7.0],
        ivars=[1.0] * 5,
        times=[day(0.5), day(1.5), day(3.5), day(4.5), day(8)],
    )

    result = method_cls().stack(stamps, binning)

    assert [s.n_stamps for s in result] == [2, 2, 1]
    # Equal ivars, so both methods give the plain mean.
    for stacked, expected in zip(result, [2.0, 15.0, 7.0]):
        np.testing.assert_allclose(stacked.flux, expected)


@all_methods
def test_stack_bin_times_are_bin_edges(geometry, method_cls):
    binning = LinearBinning(start=day(0), end=day(9), step=3 * DAY)
    stamps = make_stamps(
        geometry, fluxes=[1.0, 1.0], ivars=[1.0, 1.0], times=[day(0.5), day(4)]
    )

    result = method_cls().stack(stamps, binning)

    # Filled and empty bins both report the bin edges, not the stamp times.
    assert [s.t_start for s in result] == [day(0), day(3), day(6)]
    assert [s.t_end for s in result] == [day(3), day(6), day(9)]
    assert [s.t_mid for s in result] == [day(1.5), day(4.5), day(7.5)]
    assert all(s.t_start.tzinfo is not None for s in result)


@all_methods
def test_stack_fills_empty_bin(geometry, method_cls):
    shape, wcs = geometry
    binning = LinearBinning(start=day(0), end=day(9), step=3 * DAY)
    stamps = make_stamps(
        geometry, fluxes=[2.0, 4.0], ivars=[1.0, 1.0], times=[day(1), day(7)]
    )

    with capture_logs() as logs:
        first, empty, last = method_cls().stack(stamps, binning)

    np.testing.assert_allclose(first.flux, 2.0)
    np.testing.assert_allclose(last.flux, 4.0)
    assert empty.n_stamps == 0
    assert np.all(np.isnan(empty.flux))
    assert np.all(empty.ivar == 0)
    assert empty.flux.shape == shape
    assert empty.flux.wcs.wcs.compare(wcs.wcs)
    (no_stamps,) = events(logs, "StackingMethod.stack.no_stamps_in_bin")
    assert no_stamps["bin_start"] == day(3)
    assert no_stamps["bin_end"] == day(6)


@all_methods
def test_stack_stamp_on_edge_goes_to_later_bin(geometry, method_cls):
    binning = LinearBinning(start=day(0), end=day(6), step=3 * DAY)
    stamps = make_stamps(geometry, fluxes=[5.0], ivars=[1.0], times=[day(3)])

    before, after = method_cls().stack(stamps, binning)

    assert before.n_stamps == 0
    assert after.n_stamps == 1


@all_methods
def test_stack_drops_stamps_outside_range(geometry, method_cls):
    binning = LinearBinning(start=day(0), end=day(6), step=3 * DAY)
    stamps = make_stamps(
        geometry,
        fluxes=[100.0, 1.0, 2.0, 100.0, 100.0],
        ivars=[1.0] * 5,
        # Before start, two inside, exactly at end, after end.
        times=[day(-1), day(1), day(4), day(6), day(10)],
    )

    first, second = method_cls().stack(stamps, binning)

    assert (first.n_stamps, second.n_stamps) == (1, 1)
    np.testing.assert_allclose(first.flux, 1.0)
    np.testing.assert_allclose(second.flux, 2.0)


@all_methods
def test_stack_with_log_binning(geometry, method_cls):
    # Bins [0, 2), [2, 6), [6, 14) days.
    binning = LogBinning(start=day(0), end=day(14), first=2 * DAY, base=2)
    stamps = make_stamps(
        geometry,
        fluxes=[1.0, 2.0, 4.0, 8.0],
        ivars=[1.0] * 4,
        times=[day(1), day(3), day(5), day(10)],
    )

    result = method_cls().stack(stamps, binning)

    assert [s.n_stamps for s in result] == [1, 2, 1]
    for stacked, expected in zip(result, [1.0, 3.0, 8.0]):
        np.testing.assert_allclose(stacked.flux, expected)
    assert [s.t_end for s in result] == [day(2), day(6), day(14)]


# MeanStacking


def test_mean_stack_unequal_noise(geometry):
    fluxes = [1.0, 2.0, 6.0]
    ivars = [1.0, 4.0, 0.25]
    stamps = make_stamps(geometry, fluxes=fluxes, ivars=ivars)

    (stacked,) = MeanStacking().stack(stamps, ONE_BIN)

    # Unweighted mean: Var(mean) = sum(1/ivar) / N**2.
    n = len(fluxes)
    expected_ivar = n**2 / sum(1 / w for w in ivars)
    np.testing.assert_allclose(stacked.flux, np.mean(fluxes))
    np.testing.assert_allclose(stacked.ivar, expected_ivar)


# InverseVarianceStacking


def test_ivar_stack_unequal_noise(geometry):
    fluxes = [1.0, 2.0, 6.0]
    ivars = [1.0, 4.0, 0.25]
    stamps = make_stamps(geometry, fluxes=fluxes, ivars=ivars)

    (stacked,) = InverseVarianceStacking().stack(stamps, ONE_BIN)

    # sum(f*w) = 1 + 8 + 1.5 = 10.5, sum(w) = 5.25.
    np.testing.assert_allclose(stacked.flux, 2.0)
    np.testing.assert_allclose(stacked.ivar, 5.25)


def test_ivar_stack_weights_each_pixel_separately(geometry):
    shape, wcs = geometry
    rng = np.random.default_rng(0)
    n = 4
    flux = rng.normal(size=(n, *shape))
    ivar = rng.uniform(0.5, 5.0, size=(n, *shape))
    stamps = Stamps(
        flux_stamps=[enmap.enmap(f, wcs) for f in flux],
        ivar_stamps=[enmap.enmap(w, wcs) for w in ivar],
        times=[day(i) for i in range(n)],
    )

    (stacked,) = InverseVarianceStacking().stack(stamps, ONE_BIN)

    for y, x in [(0, 0), (3, 7), (shape[0] - 1, shape[1] - 1)]:
        f, w = flux[:, y, x], ivar[:, y, x]
        np.testing.assert_allclose(stacked.flux[y, x], np.sum(f * w) / np.sum(w))
        np.testing.assert_allclose(stacked.ivar[y, x], np.sum(w))


def test_ivar_stack_noisy_stamp_has_little_weight(geometry):
    stamps = make_stamps(geometry, fluxes=[1.0, 1.0, 100.0], ivars=[1e4, 1e4, 1e-4])

    (ivar_stacked,) = InverseVarianceStacking().stack(stamps, ONE_BIN)
    (mean_stacked,) = MeanStacking().stack(stamps, ONE_BIN)

    np.testing.assert_allclose(ivar_stacked.flux, 1.0, rtol=1e-6)
    assert np.all(np.abs(mean_stacked.flux - 1.0) > 30)


def test_ivar_stack_is_at_least_as_deep_as_mean(geometry):
    shape, wcs = geometry
    rng = np.random.default_rng(1)
    n = 6
    ivar = rng.uniform(0.1, 10.0, size=(n, *shape))
    stamps = Stamps(
        flux_stamps=[enmap.zeros(shape, wcs) for _ in range(n)],
        ivar_stamps=[enmap.enmap(w, wcs) for w in ivar],
        times=[day(i) for i in range(n)],
    )

    (ivar_stacked,) = InverseVarianceStacking().stack(stamps, ONE_BIN)
    (mean_stacked,) = MeanStacking().stack(stamps, ONE_BIN)

    # Inverse-variance weighting gives the lowest-variance linear combination,
    # so its ivar is never smaller than the unweighted mean's.
    assert np.all(ivar_stacked.ivar >= mean_stacked.ivar * (1 - 1e-12))


# Stacker.stack, with stamp() replaced so that no maps are read


class _NoMapsReader:
    def map_list(self):
        return []


def _stacker_with_fake_stamps(geometry, n_sources, make=None):
    """
    A Stacker whose stamp() returns in-memory stamps. By default source k has
    three stamps of flux k + 1 on days 0, 1 and 2; ``make(k)`` overrides that.
    """
    stacker = Stacker(reader=_NoMapsReader())
    calls = []
    make = make or (
        lambda k: make_stamps(geometry, fluxes=[float(k + 1)] * 3, ivars=[1.0] * 3)
    )

    def fake_stamp(sources, thumb_width):
        calls.append((list(sources), thumb_width))
        stacker.stamps = [make(k) for k in range(len(sources))]
        stacker._stamped_sources = list(sources)
        stacker._stamped_thumb_width = thumb_width
        return stacker.stamps

    stacker.stamp = fake_stamp
    sources = [SimpleNamespace(source_id=f"src{k}") for k in range(n_sources)]
    return stacker, sources, calls


def test_stacker_stack_returns_one_list_per_source(geometry):
    stacker, sources, _ = _stacker_with_fake_stamps(geometry, n_sources=3)

    result = stacker.stack(sources, MeanStacking(), ONE_BIN)

    assert len(result) == 3
    for k, per_source in enumerate(result):
        (stacked,) = per_source
        np.testing.assert_allclose(stacked.flux, k + 1)
        np.testing.assert_allclose(stacked.ivar, 3.0)


def test_stacker_stack_gives_light_curve_per_source(geometry):
    # Stamps on days 0, 1 and 2; bins of one day, so one stamp per bin.
    stacker, sources, _ = _stacker_with_fake_stamps(geometry, n_sources=2)
    binning = LinearBinning(start=day(0), end=day(3), step=DAY)

    result = stacker.stack(sources, MeanStacking(), binning)

    assert len(result) == 2
    for k, light_curve in enumerate(result):
        assert [s.t_start for s in light_curve] == [day(0), day(1), day(2)]
        assert [s.n_stamps for s in light_curve] == [1, 1, 1]
        for stacked in light_curve:
            np.testing.assert_allclose(stacked.flux, k + 1)


def test_stacker_stack_keeps_sources_aligned(geometry):
    # Source 1 has no usable stamps, but still gets one entry per bin.
    def make(k):
        ivar = 1.0 if k == 0 else 0.0
        return make_stamps(geometry, fluxes=[1.0] * 3, ivars=[ivar] * 3)

    stacker, sources, _ = _stacker_with_fake_stamps(geometry, n_sources=2, make=make)
    binning = LinearBinning(start=day(0), end=day(3), step=DAY)

    good, bad = stacker.stack(sources, MeanStacking(), binning)

    assert len(good) == len(bad) == 3
    assert [s.n_stamps for s in good] == [1, 1, 1]
    assert [s.n_stamps for s in bad] == [0, 0, 0]
    assert [s.t_start for s in good] == [s.t_start for s in bad]


def test_stacker_stack_reuses_stamps(geometry):
    stacker, sources, calls = _stacker_with_fake_stamps(geometry, n_sources=2)

    with capture_logs() as logs:
        stacker.stack(sources, MeanStacking(), ONE_BIN)
        stacker.stack(sources, MeanStacking(), ONE_BIN)

    assert len(calls) == 1
    assert len(events(logs, "Stacker.stack.restamping")) == 1
    assert len(events(logs, "Stacker.stack.using_cached_stamps")) == 1


def test_stacker_stack_reuses_stamps_across_binnings(geometry):
    stacker, sources, calls = _stacker_with_fake_stamps(geometry, n_sources=2)

    stacker.stack(sources, MeanStacking(), ONE_BIN)
    stacker.stack(
        sources, MeanStacking(), LinearBinning(start=day(0), end=day(3), step=DAY)
    )
    stacker.stack(sources, MeanStacking(), LogBinning(start=day(0), end=day(3)))

    assert len(calls) == 1


def test_stacker_stack_restamps_for_new_sources_or_width(geometry):
    stacker, sources, calls = _stacker_with_fake_stamps(geometry, n_sources=2)

    stacker.stack(sources, MeanStacking(), ONE_BIN)
    stacker.stack(sources[:1], MeanStacking(), ONE_BIN)
    stacker.stack(
        sources[:1],
        MeanStacking(),
        ONE_BIN,
        thumb_width=stacker._stamped_thumb_width * 2,
    )

    assert len(calls) == 3


def test_stacker_stack_logs_source_id(geometry):
    stacker, sources, _ = _stacker_with_fake_stamps(geometry, n_sources=2)

    with capture_logs() as logs:
        stacker.stack(sources, MeanStacking(), ONE_BIN)

    stacked_events = events(logs, "StackingMethod.stack.stacked")
    assert [e["source_id"] for e in stacked_events] == ["src0", "src1"]


# Stacker.stamp with in-memory maps


class _MapsReader:
    def __init__(self, maps):
        self.maps = maps

    def map_list(self):
        return self.maps


def _fake_map(geometry, time_mean):
    """A finalized-looking map with unit flux and SNR, and the given time map."""
    shape, wcs = geometry
    noop = lambda: None  # noqa: E731
    return SimpleNamespace(
        flux=enmap.ones(shape, wcs),
        snr=enmap.ones(shape, wcs),
        time_mean=time_mean,
        build=noop,
        finalize=noop,
        release=noop,
    )


def _source():
    return SimpleNamespace(source_id="src0", ra=0.0 * u.deg, dec=0.0 * u.deg)


def test_stamp_reads_time_from_time_map(geometry):
    shape, wcs = geometry
    time_map = enmap.full(shape, wcs, day(5).timestamp())
    stacker = Stacker(reader=_MapsReader([_fake_map(geometry, time_map)]))

    (stamps,) = stacker.stamp([_source()])

    (observed,) = stamps.times
    assert abs(observed - day(5)) <= datetime.timedelta(microseconds=2)


def test_stamp_raises_for_missing_time_map(geometry):
    shape, wcs = geometry
    good = _fake_map(geometry, enmap.full(shape, wcs, day(0).timestamp()))
    missing = _fake_map(geometry, None)
    stacker = Stacker(reader=_MapsReader([good, missing]))

    with capture_logs() as logs:
        with pytest.raises(ValueError, match="Map 1 .* has no time map"):
            stacker.stamp([_source()])

    (error,) = events(logs, "Stacker.stamp.missing_time_map")
    assert error["log_level"] == "error"
    assert error["map_index"] == 1


def test_stack_raises_for_missing_time_map(geometry):
    stacker = Stacker(reader=_MapsReader([_fake_map(geometry, None)]))

    with pytest.raises(ValueError, match="has no time map"):
        stacker.stack([_source()], MeanStacking(), ONE_BIN)
