import datetime

import numpy as np
from astropy import units as u
from astropy.time import Time, TimeDelta
from mapcat.toolkit import update_sky_coverage

from sotrplib.maps.database import FluxMapReader, RhoKappaMapReader
from sotrplib.sources.stacking import (
    InverseVarianceStacking,
    LinearBinning,
    Stacker,
    force_stacks,
)
from sotrplib.utils.utils import get_fwhm


def check_stacked_peaks(stacked):
    """Each test source has unit flux, so each stack should peak near 1."""
    assert len(stacked) == 3
    for per_source in stacked:
        assert len(per_source) == 1
        (stack,) = per_source
        assert stack.n_stamps > 0, "every stamp of a source was dropped"
        assert np.all(stack.ivar > 0)
        assert 0.95 <= np.amax(stack.flux) <= 1.1


def bins_around_stamps(stacker, sources, step=None):
    """
    Bins covering every stamp time, padded by a day on each side.

    The simulated time maps are written in absolute unix time and the reader
    then adds the observation start again, so the stamp times are not in the
    reader's start/end range. Build the bins from the stamp times instead.
    """
    times = [t for s in stacker.stamp(sources) for t in s.times]
    start = min(times) - datetime.timedelta(days=1)
    end = max(times) + datetime.timedelta(days=1)
    return LinearBinning(start=start, end=end, step=step or (end - start))


def test_stacker(database_sessionmaker, create_test_maps):
    d1tables, sources = create_test_maps

    with database_sessionmaker() as session:
        session.add_all(d1tables)
        session.commit()

    update_sky_coverage.core(session=database_sessionmaker)

    end_time = Time("2025-01-10T00:00:00", scale="utc")
    start_time = end_time - TimeDelta(11, format="jd")

    db_reader = RhoKappaMapReader(
        number_to_read=None,
        start_time=start_time,
        end_time=end_time,
        sources=sources,
        frequency="f090",
        array="pa5",
        rerun=True,
    )

    stacker = Stacker(reader=db_reader)
    one_bin = bins_around_stamps(stacker, sources)
    check_stacked_peaks(stacker.stack(sources, InverseVarianceStacking(), one_bin))

    db_reader = FluxMapReader(
        number_to_read=None,
        start_time=start_time,
        end_time=end_time,
        sources=sources,
        frequency="f090",
        array="pa5",
        rerun=True,
    )

    stacker = Stacker(reader=db_reader)
    one_bin = bins_around_stamps(stacker, sources)
    check_stacked_peaks(stacker.stack(sources, InverseVarianceStacking(), one_bin))

    Stamps = stacker.stamps
    for i in range(10):
        assert isinstance(Stamps[0].times[i], datetime.datetime)
        assert np.isclose(
            Stamps[0].times[i].timestamp() - start_time.unix,
            float(Time(d1tables[0].ctime).unix),
            rtol=1e-3,
        )

    # Daily bins: every map lands in exactly one bin, and every source has
    # the same number of bins.
    daily = bins_around_stamps(stacker, sources, step=datetime.timedelta(days=1))
    light_curves = stacker.stack(sources, InverseVarianceStacking(), daily)
    n_bins = len(daily.edges()) - 1
    for light_curve in light_curves:
        assert len(light_curve) == n_bins
        assert sum(s.n_stamps for s in light_curve) == len(Stamps[0].times)

    # Forced photometry on the daily stacks. Each bin with stamps measures a
    # flux near 1 Jy (as check_stacked_peaks), with the noise of the stack.
    # Each empty bin has fit_failed.
    # gaussian_fit needs a source_id, and the simulated sources do not have one.
    named = [
        s.model_copy(update={"source_id": f"src{i}"}) for i, s in enumerate(sources)
    ]
    measured = force_stacks(
        light_curves,
        named,
        frequency="f090",
        array="pa5",
        fwhm=get_fwhm("f090"),
    )
    assert len(measured) == len(sources)
    for source, light_curve, results in zip(sources, light_curves, measured):
        assert len(results) == n_bins
        for stack, result in zip(light_curve, results):
            assert result.fit_failed == (stack.n_stamps == 0)
            if stack.n_stamps > 0:
                assert 0.95 <= result.flux.to_value("Jy") <= 1.1
                center = tuple(n // 2 for n in stack.ivar.shape)
                assert np.isclose(
                    result.err_flux.to_value("Jy"), stack.ivar[center] ** -0.5
                )
                assert result.ra == source.ra
                assert result.dec == source.dec


def test_reader_gives_each_map_one_time(database_sessionmaker, create_test_maps):
    """
    A map has one sky coverage row for each cell that it covers. A map that
    covers two cells with a source in each must still come one time.
    """
    from mapcat.database import DepthOneMapTable, SkyCoverageTable
    from mapcat.toolkit.update_sky_coverage import dec_to_index, ra_to_index
    from sqlmodel import select

    d1tables, sources = create_test_maps
    with database_sessionmaker() as session:
        if session.execute(select(DepthOneMapTable)).first() is None:
            session.add_all(d1tables)
            session.commit()
    update_sky_coverage.core(session=database_sessionmaker)

    source = sources[0]
    # A second source in a different coverage cell. Add that cell to one map.
    other = source.model_copy(update={"ra": source.ra + 30 * u.deg})
    x, y = (
        ra_to_index(other.ra.to_value("deg")),
        dec_to_index(other.dec.to_value("deg")),
    )
    assert x != ra_to_index(source.ra.to_value("deg"))

    with database_sessionmaker() as session:
        map_id = session.execute(select(DepthOneMapTable.map_id)).scalars().first()
        extra = SkyCoverageTable(x=x, y=y, map_id=map_id)
        session.add(extra)
        session.commit()

    try:
        end_time = Time("2025-01-10T00:00:00", scale="utc")
        reader = RhoKappaMapReader(
            number_to_read=None,
            start_time=end_time - TimeDelta(11, format="jd"),
            end_time=end_time,
            sources=[source, other],
            frequency="f090",
            array="pa5",
            rerun=True,
        )
        ids = [m.mapcat_id for m in reader.map_list()]
    finally:
        with database_sessionmaker() as session:
            session.delete(session.merge(extra))
            session.commit()

    assert map_id in ids
    assert len(ids) == len(set(ids))
