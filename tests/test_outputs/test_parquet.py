"""
Tests the parquet output backend.
"""

import asyncio
from io import BytesIO
from uuid import UUID

import pandas as pd
import pytest
import uuid7
from astropy import units as u
from astropy.time import TimezoneInfo
from lightcurvedb.storage.parquet.flux import PandasFluxMeasurementStorage

from sotrplib.flags import (
    FLAG_BITS,
    BlindSearchFlag,
    FlagFilter,
    ForcedPhotometryFlag,
    MapFlag,
    flag_mask,
)
from sotrplib.outputs.parquet import ParquetOutput
from sotrplib.sifter.core import SifterResult
from sotrplib.sources.finding import convert_outstruct_to_measured_source_objects

from .helpers import make_candidate

UTC = TimezoneInfo(tzname="utc")


def parquet_source_ids(frame):
    # Depending on the Pandas/PyArrow versions, UUIDs round-trip as UUIDs or bytes.
    return [
        UUID(bytes=value) if isinstance(value, bytes) else value
        for value in frame["source_id"]
    ]


@pytest.fixture
def candidate():
    return make_candidate(uuid7.create(), flux_mjy=42.0, with_thumbnail=True)


@pytest.fixture
def output(tmp_path):
    return ParquetOutput(directory=tmp_path)


def test_create_sources_deduplicates_crossmatches(output, candidate):
    sources = output.create_sources([candidate, candidate.model_copy()])

    assert len(sources) == 1
    assert sources.iloc[0]["source_id"] == candidate.crossmatches[0].catalog_idx
    assert sources.iloc[0]["name"] == "TestSource"
    assert sources.iloc[0]["ra"] == pytest.approx(10.1)
    assert sources.iloc[0]["dec"] == pytest.approx(5.1)


def test_output_preserves_mixed_catalog_ids(tmp_path, output, candidate):
    registered = candidate.model_copy(deep=True)
    registered.catalog_name = registered.crossmatches[0].catalog_name = "registered"
    registered.source_id = registered.crossmatches[0].source_id = "ACT entry"
    registered.crossmatches[0].catalog_idx = "ACT entry"
    registered.measurement_id = uuid7.create()
    output.output([candidate, registered], SifterResult([], [], []), "mixed")

    sources = pd.read_parquet(tmp_path / "mixed_sources.parquet")
    ids = parquet_source_ids(sources)
    assert ids[0] == candidate.crossmatches[0].catalog_idx
    assert ids[1].version == 5 and ids[1] != ids[0]
    assert sources["name"].tolist() == ["TestSource", "ACT entry"]
    for product in ("lightcurves", "cutouts"):
        rows = pd.read_parquet(tmp_path / f"mixed_{product}.parquet")
        assert parquet_source_ids(rows) == ids


@pytest.mark.parametrize(
    ("catalog", "error"),
    [("socat", "requires a UUID"), ("ACT", "requires a catalog_idx")],
)
def test_display_name_requires_catalog_key(output, candidate, catalog, error):
    candidate.crossmatches[0].catalog_name = catalog
    candidate.crossmatches[0].catalog_idx = None
    with pytest.raises(ValueError, match=error):
        output.create_sources([candidate])


def test_moving_source_keeps_only_its_measured_position(output, candidate):
    candidate.crossmatches[0].source_type = "sso"
    sources = output.create_sources([candidate])
    assert sources.iloc[0]["source_id"] == candidate.crossmatches[0].catalog_idx
    assert sources.iloc[0][["ra", "dec"]].isna().all()

    fluxes = output.create_lightcurves([candidate], map_id=None)
    assert fluxes.iloc[0]["source_id"] == candidate.crossmatches[0].catalog_idx
    assert fluxes.iloc[0]["ra"] == pytest.approx(candidate.ra.to_value("deg"))
    assert fluxes.iloc[0]["dec"] == pytest.approx(candidate.dec.to_value("deg"))


@pytest.mark.parametrize("with_optional_fields", [True, False])
def test_create_lightcurve(output, candidate, with_optional_fields):
    if not with_optional_fields:
        candidate.err_ra = candidate.err_dec = candidate.err_flux = None
        candidate.observation_mean_time = None
    map_id = uuid7.create()

    lightcurve = output.create_lightcurves([candidate], map_id=map_id)

    assert len(lightcurve) == 1
    row = lightcurve.iloc[0]
    assert row["measurement_id"] == candidate.measurement_id
    assert row["map_id"] == map_id
    assert row["flux"] == pytest.approx(42.0)
    if with_optional_fields:
        assert row["ra_uncertainty"] == pytest.approx(0.001)
        assert row["dec_uncertainty"] == pytest.approx(0.002)
        assert row["flux_err"] == pytest.approx(1.0)
        assert row["time"] == candidate.observation_mean_time.to_datetime(timezone=UTC)
    else:
        assert (
            row[["ra_uncertainty", "dec_uncertainty", "flux_err", "time"]].isna().all()
        )


@pytest.mark.parametrize("include_noise", [False, True])
def test_create_sifter_lightcurve_filters_noise(output, candidate, include_noise):
    transient = candidate.model_copy(update={"measurement_id": uuid7.create()})
    noise = candidate.model_copy(update={"measurement_id": uuid7.create()})
    sifter_result = SifterResult([candidate], [transient], [noise])
    output.output_noise_candidates = include_noise

    lightcurve = output.create_sifter_lightcurves(sifter_result, map_id=None)

    expected_ids = [candidate.measurement_id, transient.measurement_id]
    if include_noise:
        expected_ids.append(noise.measurement_id)
    assert lightcurve["measurement_id"].tolist() == expected_ids
    assert lightcurve["assignment"].tolist() == ([2, 2, 3] if include_noise else [2, 2])
    if include_noise:
        source_id = lightcurve.iloc[-1]["source_id"]
        assert source_id.version == 7
        assert source_id != noise.measurement_id
        assert source_id != candidate.crossmatches[0].catalog_idx
        assert lightcurve.iloc[-1]["extra"]["catalog_source_id"] == str(
            candidate.crossmatches[0].catalog_idx
        )


def test_output_assigns_uuid7_to_standalone_blind_detections(
    tmp_path, output, candidate
):
    peak = {
        "ra": candidate.ra,
        "dec": candidate.dec,
        "peakval": candidate.flux,
        "peaksig": 42.0,
        "semimajor_sigma": 1 * u.arcmin,
        "semiminor_sigma": 1 * u.arcmin,
        "orientation": 0 * u.deg,
    }
    transient, noise = convert_outstruct_to_measured_source_objects({0: peak, 1: peak})
    noise.crossmatches = candidate.crossmatches
    detections = [transient, noise]
    for detection in detections:
        detection.thumbnail = candidate.thumbnail
        detection.thumbnail_unit = candidate.thumbnail_unit
    expected_ids = [detection.source_id for detection in detections]

    output.output_noise_candidates = True
    output.output([], SifterResult([], [transient], [noise]), "blind")

    lightcurves = pd.read_parquet(tmp_path / "blind_lightcurves.parquet")
    cutouts = pd.read_parquet(tmp_path / "blind_cutouts.parquet")
    source_ids = parquet_source_ids(lightcurves)
    assert source_ids == parquet_source_ids(cutouts) == expected_ids
    assert lightcurves["assignment"].tolist() == [1, 3]
    assert lightcurves["measurement_id"].tolist() == cutouts["measurement_id"].tolist()
    assert len(set(source_ids)) == 2
    for source_id, detection in zip(source_ids, detections):
        assert source_id.version == 7
        assert source_id != detection.measurement_id


@pytest.mark.parametrize("populated", [True, False])
def test_output_writes_parquet_files(tmp_path, output, candidate, populated):
    map_id = uuid7.create()
    forced = [candidate] if populated else []
    transient = candidate.model_copy(
        update={
            "measurement_id": uuid7.create(),
            "group_id": uuid7.create(),
            "crossmatches": None,
            "flags": [],
        },
        deep=True,
    )
    transient.add_flag(ForcedPhotometryFlag(code="wide_fit"))
    sifted = [transient] if populated else []
    output.output(
        forced_photometry_candidates=forced,
        sifter_result=SifterResult([], sifted, []),
        map_name="test_map",
        mapcat_id=map_id,
    )

    sources = pd.read_parquet(tmp_path / f"{map_id}_sources.parquet")
    lightcurve = pd.read_parquet(tmp_path / f"{map_id}_lightcurves.parquet")
    cutouts = pd.read_parquet(tmp_path / f"{map_id}_cutouts.parquet")
    assert len(sources) == len(forced)
    assert len(lightcurve) == len(cutouts) == len(forced) + len(sifted)
    for frame in (lightcurve, cutouts):
        assert frame["assignment"].dtype == "int64"
        assert frame["frequency"].dtype == "Int64"
        assert frame["assignment"].tolist() == ([0, 1] if populated else [])
        for column in ("flags", "flag_overrides"):
            assert frame[column].dtype == "uint32"
        assert frame["flag_overrides"].eq(0).all()
    if populated:
        source_id = candidate.crossmatches[0].catalog_idx
        assert parquet_source_ids(sources) == [source_id]
        assert parquet_source_ids(lightcurve) == [source_id, transient.group_id]
        assert lightcurve["flags"].tolist() == [0, 0]
        assert lightcurve["map_type"].tolist() == ["depth1_map", "depth1_map"]
        assert lightcurve["mapcat_catalog"].tolist() == ["default", "default"]
        assert lightcurve["photometry_product"].tolist() == ["forced", "blind"]
        assert parquet_source_ids(cutouts) == parquet_source_ids(lightcurve)
        assert lightcurve.iloc[0]["flux"] == pytest.approx(42.0)
        assert lightcurve.iloc[0]["extra"] is None
        assert list(lightcurve.iloc[1]["extra"]["flags"]) == ["forced.wide_fit"]
        assert (
            cutouts["measurement_id"].tolist() == lightcurve["measurement_id"].tolist()
        )
        assert cutouts.iloc[0]["units"] == "mJy"


def test_output_skips_registered_map_measurement_without_required_metadata(
    tmp_path, output, candidate
):
    invalid = candidate.model_copy(
        update={"measurement_id": uuid7.create(), "frequency": None}
    )
    map_id = uuid7.create()
    output.output([candidate, invalid], SifterResult([], [], []), "test_map", map_id)

    for product in ("lightcurves", "cutouts"):
        rows = pd.read_parquet(tmp_path / f"{map_id}_{product}.parquet")
        assert len(rows) == 1
        assert rows.iloc[0]["frequency"] == 90


def test_lightcurves_have_flags_in_extra(tmp_path, output, candidate):
    candidate.add_flag(ForcedPhotometryFlag(code="nearby_source"))
    map_id = uuid7.create()
    output.output(
        forced_photometry_candidates=[candidate],
        sifter_result=SifterResult([], [], []),
        map_name="test_map",
        mapcat_id=map_id,
    )
    lightcurve = pd.read_parquet(tmp_path / f"{map_id}_lightcurves.parquet")
    assert list(lightcurve.iloc[0]["extra"]["flags"]) == ["forced.nearby_source"]
    ## an INFO flag sets no bit
    assert lightcurve.iloc[0]["flags"] == 0


def test_flag_mask_in_lightcurves_and_cutouts(tmp_path, output, candidate):
    candidate.add_flag(ForcedPhotometryFlag(code="poor_fit"))
    candidate.add_flag(MapFlag(code="no_hits"))
    map_id = uuid7.create()
    output.output(
        forced_photometry_candidates=[candidate],
        sifter_result=SifterResult([], [], []),
        map_name="test_map",
        mapcat_id=map_id,
    )
    expected = flag_mask(candidate.flags)
    assert expected == (1 << FLAG_BITS["forced.poor_fit"]) | 1
    for table in ("lightcurves", "cutouts"):
        frame = pd.read_parquet(tmp_path / f"{map_id}_{table}.parquet")
        assert frame.iloc[0]["flags"] == expected


def test_flag_filter_applies_to_all_tables(tmp_path, candidate):
    output = ParquetOutput(
        directory=tmp_path,
        flag_filter=FlagFilter(exclude_flags=["forced.wide_fit", "blind.flare"]),
    )
    excluded = candidate.model_copy(
        update={"measurement_id": uuid7.create(), "source_id": "Excluded"},
        deep=True,
    )
    excluded.add_flag(ForcedPhotometryFlag(code="wide_fit"))
    flare = candidate.model_copy(update={"measurement_id": uuid7.create()}, deep=True)
    flare.add_flag(BlindSearchFlag(code="flare"))
    map_id = uuid7.create()
    output.output(
        forced_photometry_candidates=[candidate, excluded],
        sifter_result=SifterResult([], [flare], []),
        map_name="test_map",
        mapcat_id=map_id,
    )
    sources = pd.read_parquet(tmp_path / f"{map_id}_sources.parquet")
    lightcurve = pd.read_parquet(tmp_path / f"{map_id}_lightcurves.parquet")
    cutouts = pd.read_parquet(tmp_path / f"{map_id}_cutouts.parquet")
    assert len(lightcurve) == len(cutouts) == 1
    source_id = candidate.crossmatches[0].catalog_idx
    for frame in (sources, lightcurve, cutouts):
        assert parquet_source_ids(frame) == [source_id]


def test_fully_filtered_lightcurve_can_be_ingested(tmp_path, candidate):
    candidate.add_flag(MapFlag(code="pointing_residuals_high"))
    output = ParquetOutput(
        directory=tmp_path, flag_filter=FlagFilter(exclude_severity="BAD")
    )
    output.output(
        forced_photometry_candidates=[candidate],
        sifter_result=SifterResult([], [], []),
        map_name="filtered",
    )

    path = tmp_path / "filtered_lightcurves.parquet"
    assert pd.read_parquet(path).empty
    storage = PandasFluxMeasurementStorage(tmp_path / "ingested")
    asyncio.run(storage.ingest_dataframe(BytesIO(path.read_bytes())))
