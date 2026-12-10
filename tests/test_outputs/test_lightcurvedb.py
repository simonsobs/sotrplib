"""
Tests for LightcurveDBOutput using the same source UUID as SOCat.

Verification reads the parquet backend's files directly rather than
through higher-level lightcurvedb read APIs (e.g. get_source_lightcurve),
since those return aggregated/binned lightcurve structures rather than
raw per-measurement rows -- reading the parquet files is simpler and more
direct for asserting exactly what got written.
"""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import astropy.units as u
import pandas as pd
import pyarrow.parquet as pq
import pytest
import uuid7
from astropy.coordinates import ICRS
from lightcurvedb.client.sync import StorageClient
from lightcurvedb.config import Settings
from lightcurvedb.models.flux import FluxMeasurement, MeasurementMetadata
from socat.client.db import Client

from sotrplib.flags import FlagFilter, ForcedPhotometryFlag
from sotrplib.outputs.lightcurvedb import LightcurveDBOutput, lightcurvedb_ra
from sotrplib.sifter.core import SifterResult

from .helpers import make_candidate


@pytest.fixture
def lightcurvedb_settings(tmp_path):
    return Settings(backend_type="parquet", parquet_base_path=str(tmp_path))


def _register_source(settings: Settings) -> uuid7.UUID:
    with StorageClient(settings) as storage:
        catalog = Client(storage=storage)
        return catalog.create_source(
            name="Test", position=ICRS(10.0 * u.deg, 5.0 * u.deg)
        ).source_id


def test_output_uploads_flux_measurement_with_uuid_crossmatch(
    tmp_path, lightcurvedb_settings
):
    source_id = _register_source(lightcurvedb_settings)

    candidates = [
        make_candidate(source_id, flux_mjy=21.0, with_thumbnail=False),
        make_candidate(source_id, flux_mjy=42.0, with_thumbnail=False),
    ]
    candidates[1].crossmatches[0].catalog_idx = None
    candidates[1].crossmatches[0].source_id = source_id
    output = LightcurveDBOutput(settings=lightcurvedb_settings, upsert_sources=False)

    output.output(
        forced_photometry_candidates=candidates,
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    fluxes = pd.read_parquet(tmp_path / "fluxes" / f"{source_id}.parquet")
    assert sorted(fluxes["flux"]) == pytest.approx([0.021, 0.042])  # mJy -> Jy


def test_output_links_cutout_to_correct_measurement(tmp_path, lightcurvedb_settings):
    """The cutout must be linked to the measurement it actually belongs to,
    not any other measurement in the same batch -- this is what broke when
    create_batch()'s (nonexistent) return value was used for the linkage
    instead of each FluxMeasurement's own measurement_id."""
    source_id = _register_source(lightcurvedb_settings)

    no_thumb = make_candidate(source_id, flux_mjy=10.0, with_thumbnail=False)
    with_thumb = make_candidate(source_id, flux_mjy=20.0, with_thumbnail=True)

    output = LightcurveDBOutput(settings=lightcurvedb_settings, upsert_sources=False)
    output.output(
        forced_photometry_candidates=[no_thumb, with_thumb],
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    fluxes = pd.read_parquet(tmp_path / "fluxes" / f"{source_id}.parquet")
    assert len(fluxes) == 2

    twenty_mjy_id = fluxes.index[
        fluxes["flux"].apply(lambda f: f == pytest.approx(0.020))
    ][0]
    ten_mjy_id = fluxes.index[
        fluxes["flux"].apply(lambda f: f == pytest.approx(0.010))
    ][0]

    cutouts = pd.read_parquet(tmp_path / "cutouts" / f"{source_id}.parquet")
    assert len(cutouts) == 1
    assert str(cutouts.index[0]) == str(twenty_mjy_id)
    assert str(cutouts.index[0]) != str(ten_mjy_id)


def test_output_preserves_map_provenance(tmp_path, lightcurvedb_settings):
    if "map_id" not in MeasurementMetadata(map_id="probe").model_dump():
        pytest.skip("Installed lightcurvedb predates map provenance metadata")
    source_id = _register_source(lightcurvedb_settings)
    candidate = make_candidate(source_id, flux_mjy=42.0, with_thumbnail=False)
    candidate.map_id = uuid7.create()
    candidate.map_type = "coadd"
    output = LightcurveDBOutput(
        settings=lightcurvedb_settings,
        mapcat_catalog="lat-depth1",
    )

    output.output(
        forced_photometry_candidates=[candidate],
        sifter_result=SifterResult([], [], []),
        map_name="test_map",
        mapcat_id=uuid7.create(),
    )

    extra = pd.read_parquet(tmp_path / "fluxes" / f"{source_id}.parquet").iloc[0][
        "extra"
    ]
    assert extra["map_id"] == str(candidate.map_id)
    assert extra["map_type"] == "coadd"
    assert extra["mapcat_catalog"] == "lat-depth1"
    assert extra["photometry_product"] == "forced"


def test_output_logs_map_fit_failure_without_writing_flux():
    if not hasattr(FluxMeasurement, "map_photometry_key"):
        pytest.skip("Installed lightcurvedb predates source–map outcome writes")
    fluxes = SimpleNamespace(create_for_map=AsyncMock())

    @asynccontextmanager
    async def backend():
        yield SimpleNamespace(fluxes=fluxes)

    logger = Mock()
    output = LightcurveDBOutput(
        settings=SimpleNamespace(backend=backend()),
        create_instruments=False,
        log=logger,
    )
    socat_id = uuid7.create()
    candidate = make_candidate(socat_id, flux_mjy=42.0, with_thumbnail=False)
    candidate.map_id = uuid7.create()
    candidate.map_type = "depth1_map"
    candidate.flux = None
    measurement, cutout = output._convert_internal_to_lightcurvedb_source(
        candidate, {socat_id}
    )

    assert asyncio.run(output._upload_sources([measurement], [cutout])) == 0
    fluxes.create_for_map.assert_not_awaited()
    logger.warning.assert_called_once_with(
        "lightcurvedb.output.skipping_failed_map_photometry",
        source_id=str(socat_id),
        map_id=str(candidate.map_id),
        map_type="depth1_map",
        mapcat_catalog="default",
        photometry_product="forced",
        reason="Forced photometry returned no usable flux",
    )


@pytest.mark.parametrize("source_type", ["star", "sso"])
def test_output_creates_unregistered_source_when_upsert_enabled(
    tmp_path, lightcurvedb_settings, source_type
):
    """A copied catalog entry keeps its UUID when upsert_sources is enabled."""
    source_id = uuid7.create()
    candidate = make_candidate(source_id, flux_mjy=42.0, with_thumbnail=False)
    candidate.crossmatches[0].source_type = source_type
    output = LightcurveDBOutput(settings=lightcurvedb_settings, upsert_sources=True)

    output.output(
        forced_photometry_candidates=[candidate],
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    sources = pd.read_parquet(tmp_path / "sources.parquet")
    assert len(sources) == 1
    assert sources.index[0] == str(source_id)
    if source_type == "sso":
        assert sources.iloc[0][["ra", "dec"]].isna().all()

    fluxes = pd.read_parquet(tmp_path / "fluxes" / f"{source_id}.parquet")
    assert len(fluxes) == 1
    assert fluxes.iloc[0]["ra"] == pytest.approx(candidate.ra.to_value("deg"))
    assert fluxes.iloc[0]["dec"] == pytest.approx(candidate.dec.to_value("deg"))
    assert fluxes.iloc[0]["flux"] == pytest.approx(0.042)


@pytest.mark.parametrize("empty_source_table_exists", [False, True])
def test_output_skips_unregistered_source_when_upsert_disabled(
    tmp_path, lightcurvedb_settings, empty_source_table_exists
):
    """An unregistered UUID is skipped when upsert_sources is disabled."""
    source_id = uuid7.create()
    candidate = make_candidate(source_id, flux_mjy=42.0, with_thumbnail=False)
    output = LightcurveDBOutput(settings=lightcurvedb_settings, upsert_sources=False)
    sources_path = tmp_path / "sources.parquet"
    if empty_source_table_exists:
        _register_source(lightcurvedb_settings)
        empty_table = pq.read_table(sources_path).slice(0, 0)
        pq.write_table(empty_table, sources_path)

    # Must not raise, even though the source was never registered.
    output.output(
        forced_photometry_candidates=[candidate],
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    if sources_path.exists():
        assert pd.read_parquet(sources_path).empty
    assert not any((tmp_path / "fluxes").glob("*.parquet"))


def test_output_uses_measurement_frequency_and_array(tmp_path, lightcurvedb_settings):
    """Each flux row and cutout must carry the band and the tube of its own
    measurement. Previously all rows were written as 90 GHz, module i1."""
    source_id = _register_source(lightcurvedb_settings)

    f150_i3 = make_candidate(source_id, flux_mjy=10.0, with_thumbnail=True)
    f150_i3.frequency = 150.0 * u.GHz
    f150_i3.array = "i3"
    f280_c1 = make_candidate(source_id, flux_mjy=20.0, with_thumbnail=True)
    f280_c1.frequency = 280.0 * u.GHz
    f280_c1.array = "c1"

    output = LightcurveDBOutput(settings=lightcurvedb_settings, upsert_sources=False)
    output.output(
        forced_photometry_candidates=[f150_i3, f280_c1],
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    fluxes = pd.read_parquet(tmp_path / "fluxes" / f"{source_id}.parquet")
    by_flux = {round(row["flux"], 6): row for _, row in fluxes.iterrows()}
    assert by_flux[0.01]["frequency"] == 150
    assert by_flux[0.01]["module"] == "i3"
    assert by_flux[0.02]["frequency"] == 280
    assert by_flux[0.02]["module"] == "c1"

    cutouts = pd.read_parquet(tmp_path / "cutouts" / f"{source_id}.parquet")
    assert sorted(zip(cutouts["frequency"], cutouts["module"])) == [
        (150, "i3"),
        (280, "c1"),
    ]


def test_output_skips_measurement_without_array(tmp_path, lightcurvedb_settings):
    """A measurement with no array (or no frequency) is skipped. The output
    must not write a guessed band or tube."""
    source_id = _register_source(lightcurvedb_settings)

    good = make_candidate(source_id, flux_mjy=10.0, with_thumbnail=False)
    no_array = make_candidate(source_id, flux_mjy=20.0, with_thumbnail=False)
    no_array.array = None

    output = LightcurveDBOutput(settings=lightcurvedb_settings, upsert_sources=False)
    output.output(
        forced_photometry_candidates=[good, no_array],
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    fluxes = pd.read_parquet(tmp_path / "fluxes" / f"{source_id}.parquet")
    assert len(fluxes) == 1
    assert fluxes.iloc[0]["flux"] == pytest.approx(0.010)


def test_output_wraps_ra_to_lightcurvedb_range(tmp_path, lightcurvedb_settings):
    """lightcurvedb keeps RA in [-180, 180). A source and a measurement at
    RA 351.9 deg must be written at -8.1 deg."""
    source_id = uuid7.create()
    candidate = make_candidate(source_id, flux_mjy=42.0, with_thumbnail=False)
    candidate.ra = 351.9 * u.deg
    output = LightcurveDBOutput(settings=lightcurvedb_settings, upsert_sources=True)

    output.output(
        forced_photometry_candidates=[candidate],
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    sources = pd.read_parquet(tmp_path / "sources.parquet")
    assert sources.iloc[0]["ra"] == pytest.approx(-8.1)
    fluxes = pd.read_parquet(tmp_path / "fluxes" / f"{sources.index[0]}.parquet")
    assert fluxes.iloc[0]["ra"] == pytest.approx(-8.1)


@pytest.mark.parametrize(
    "ra, expected", [(0.0, 0.0), (179.9, 179.9), (180.0, -180.0), (359.0, -1.0)]
)
def test_lightcurvedb_ra(ra, expected):
    assert lightcurvedb_ra(ra) == pytest.approx(expected)


def _instruments(settings: Settings) -> set[tuple[int, str]]:
    async def _get():
        async with settings.backend as backend:
            return await backend.instruments.get_all()

    return {(i.frequency, i.module) for i in asyncio.run(_get())}


def test_output_creates_missing_instruments(tmp_path, lightcurvedb_settings):
    """Each flux row refers to an instrument (frequency, module). The output
    creates the instruments that are not registered, one time each."""
    source_id = _register_source(lightcurvedb_settings)
    candidates = []
    for flux, band, array in [
        (10.0, 150.0, "i6"),
        (20.0, 220.0, "i5"),
        (30.0, 150.0, "i6"),
    ]:
        candidate = make_candidate(source_id, flux_mjy=flux, with_thumbnail=False)
        candidate.frequency = band * u.GHz
        candidate.array = array
        candidates.append(candidate)

    output = LightcurveDBOutput(settings=lightcurvedb_settings, upsert_sources=False)
    for _ in range(2):
        output.output(
            forced_photometry_candidates=candidates,
            sifter_result=SifterResult(
                source_candidates=[], transient_candidates=[], noise_candidates=[]
            ),
            map_name="test_map",
        )

    assert _instruments(lightcurvedb_settings) == {(150, "i6"), (220, "i5")}


def test_output_does_not_create_instruments_when_disabled(
    tmp_path, lightcurvedb_settings
):
    source_id = _register_source(lightcurvedb_settings)
    candidate = make_candidate(source_id, flux_mjy=10.0, with_thumbnail=False)
    output = LightcurveDBOutput(
        settings=lightcurvedb_settings, upsert_sources=False, create_instruments=False
    )
    output.output(
        forced_photometry_candidates=[candidate],
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    assert _instruments(lightcurvedb_settings) == set()


def test_output_writes_flags_and_applies_flag_filter(tmp_path, lightcurvedb_settings):
    source_id = _register_source(lightcurvedb_settings)

    good = make_candidate(source_id, flux_mjy=10.0, with_thumbnail=False)
    good.add_flag(ForcedPhotometryFlag(code="wide_fit"))
    bad = make_candidate(source_id, flux_mjy=20.0, with_thumbnail=False)
    bad.add_flag(ForcedPhotometryFlag(code="poor_fit"))

    output = LightcurveDBOutput(
        settings=lightcurvedb_settings,
        flag_filter=FlagFilter(exclude_severity="BAD"),
    )
    output.output(
        forced_photometry_candidates=[good, bad],
        sifter_result=SifterResult(
            source_candidates=[], transient_candidates=[], noise_candidates=[]
        ),
        map_name="test_map",
    )

    fluxes = pd.read_parquet(tmp_path / "fluxes" / f"{source_id}.parquet")
    assert len(fluxes) == 1
    assert fluxes.iloc[0]["flux"] == pytest.approx(0.010)
    assert list(fluxes.iloc[0]["extra"]["flags"]) == ["forced.wide_fit"]
    assert fluxes.iloc[0]["flags"] == 0  # wide_fit is WARNING: no bit
    assert fluxes.iloc[0]["flag_overrides"] == 0
