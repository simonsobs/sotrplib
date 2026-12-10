"""
Tests for the SOCat source catalog integration
"""

import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from astropy import units as u
from astropy.coordinates import ICRS, SkyCoord
from astropy.time import Time, TimeDelta


def test_socat_read(socat_pickle):
    """
    Test that the socat pickle fixture works.
    """

    os.environ["socat_client_client_type"] = "pickle"
    os.environ["socat_client_pickle_path"] = str(socat_pickle)

    from sotrplib.source_catalog.socat import SOCat

    cat = SOCat()

    sources = cat.get_all_sources(t=Time.now())

    assert len(sources) == 128


def test_socat_pickle_roundtrip(socat_pickle):
    """
    Test that SOCat can be pickled (e.g. sent to prefect's process-pool
    workers) without its unpicklable client, and reconnects on unpickling.
    """

    os.environ["socat_client_client_type"] = "pickle"
    os.environ["socat_client_pickle_path"] = str(socat_pickle)

    import cloudpickle

    from sotrplib.source_catalog.socat import SOCat

    cat = SOCat()
    assert "catalog" not in cat.__getstate__()

    restored = cloudpickle.loads(cloudpickle.dumps(cat))

    assert restored.catalog is not cat.catalog
    assert len(restored.get_all_sources(t=Time.now())) == 128


def test_socat_source_generator(socat_pickle):
    """
    Test that the socat source generator works.
    """

    os.environ["socat_client_client_type"] = "pickle"
    os.environ["socat_client_pickle_path"] = str(socat_pickle)

    from sotrplib.sims.sim_source_generators import SOCatSourceGenerator

    flare_start = Time.now()
    flare_end = flare_start + TimeDelta(1, format="jd")
    flare_width_shortest = TimeDelta(3600, format="sec")
    flare_width_longest = flare_width_shortest * 2.0

    source_generator = SOCatSourceGenerator(
        fraction_fixed=0.5,
        fraction_gaussian=0.25,
        flare_earliest_time=flare_start,
        flare_latest_time=flare_end,
        flare_width_shortest=flare_width_shortest,
        flare_width_longest=flare_width_longest,
        peak_amplitude_maximum_factor=10.0,
        peak_amplitude_minimum_factor=1.0,
    )

    sources, catalog = source_generator.generate()

    assert len(sources) == int(0.75 * 128)
    assert len(catalog.sources) == len(sources)
    for source in catalog.sources:
        assert source.catalog_name == "socat"
        assert source.crossmatches[0].catalog_idx == source.source_id


def test_add_sources_keeps_existing_uuids(tmp_path, monkeypatch):
    from sotrplib.source_catalog.socat import SOCat
    from sotrplib.sources.sources import CrossMatch, RegisteredSource

    monkeypatch.setenv("socat_client_client_type", "db")
    monkeypatch.setenv("LIGHTCURVEDB_BACKEND_TYPE", "sqlite")
    monkeypatch.setenv("LIGHTCURVEDB_SQLITE_PATH", str(tmp_path / "sources.sqlite"))
    catalog = SOCat()
    native, matched = uuid4(), uuid4()
    position = {"ra": 10 * u.deg, "dec": 5 * u.deg}
    catalog.add_sources(
        [
            RegisteredSource(source_id=str(native), **position),
            RegisteredSource(
                source_id="named",
                crossmatches=[
                    CrossMatch(
                        source_id="named", catalog_idx=matched, catalog_name="socat"
                    )
                ],
                **position,
            ),
            RegisteredSource(source_id="new entry", **position),
        ]
    )

    assert catalog.source_by_id(native).source_id == native
    source = catalog.source_by_id(matched)
    assert source.source_id == "named"
    assert source.crossmatches[0].catalog_idx == matched
    assert {s.source_id for s in catalog.get_sources_in_box()} == {
        native,
        "named",
        "new entry",
    }


@pytest.mark.parametrize("has_start", [False, True])
def test_native_catalog_without_complete_map_times(tmp_path, monkeypatch, has_start):
    from sotrplib.source_catalog.socat import SOCat

    monkeypatch.setenv("socat_client_client_type", "db")
    monkeypatch.setenv("LIGHTCURVEDB_BACKEND_TYPE", "sqlite")
    monkeypatch.setenv("LIGHTCURVEDB_SQLITE_PATH", str(tmp_path / "observatory.sqlite"))
    catalog = SOCat()
    entries = [
        # RA, flux (mJy), monitored. The first source is unnamed.
        (2, 10, True),
        (3, 1, True),
        (4, None, True),
        (5, 10, False),
        (8, 10, True),
        (20, 10, True),
    ]
    ids = []
    for ra, flux, monitored in entries:
        entry = catalog.catalog.create_source(
            source_id=uuid4(),
            position=ICRS(ra=ra * u.deg, dec=0 * u.deg),
            name=None if ra == 2 else f"source {ra}",
            flux=None if flux is None else flux * u.mJy,
            flags={"monitored": monitored},
        )
        ids.append(entry.source_id)

    observation = SimpleNamespace(
        observation_start=Time("2025-01-01") if has_start else None,
        observation_time=Time("2025-01-01") if has_start else None,
        observation_end=None,
        mapcat_id=None,
        sky_box=(SkyCoord(0, -1, unit="deg"), SkyCoord(10, 1, unit="deg")),
        map_resolution=1 * u.arcmin,
        filter_sources=lambda coords: (coords.ra.deg < 6, None),
    )
    assert catalog.source_by_id(ids[0]).source_id == ids[0]
    (match,) = catalog.crossmatch(2 * u.deg, 0 * u.deg, 0.1 * u.deg, "closest")
    assert match.catalog_idx == ids[0]
    in_map = catalog.get_sources_in_map(observation)
    assert {s.crossmatches[0].catalog_idx for s in in_map} == set(ids[:4])
    selected = catalog.forced_photometry_sources(
        observation, flux_lower_limit=5 * u.mJy
    )
    assert [s.crossmatches[0].catalog_idx for s in selected] == ids[:1]
