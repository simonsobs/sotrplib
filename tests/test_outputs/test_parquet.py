"""
Tests the parquet output backend.
"""

import pandas as pd
import pytest
import uuid7
from astropy.time import TimezoneInfo

from sotrplib.outputs.parquet import ParquetOutput
from sotrplib.sifter.core import SifterResult

from .helpers import make_candidate

UTC = TimezoneInfo(tzname="utc")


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
    ids = sources["source_id"].tolist()
    assert ids[0] == candidate.crossmatches[0].catalog_idx.bytes
    assert len(ids[1]) == 16 and ids[1] != ids[0]
    assert sources["name"].tolist() == ["TestSource", "ACT entry"]
    for product in ("lightcurves", "cutouts"):
        rows = pd.read_parquet(tmp_path / f"mixed_{product}.parquet")
        assert rows["source_id"].tolist() == ids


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
        assert lightcurve.iloc[-1]["source_id"] == noise.measurement_id
        assert lightcurve.iloc[-1]["extra"]["catalog_source_id"] == str(
            candidate.crossmatches[0].catalog_idx
        )


@pytest.mark.parametrize("populated", [True, False])
def test_output_writes_parquet_files(tmp_path, output, candidate, populated):
    map_id = uuid7.create()
    forced = [candidate] if populated else []
    transient = candidate.model_copy(
        update={
            "measurement_id": uuid7.create(),
            "group_id": uuid7.create(),
            "crossmatches": None,
            "flags": ["wide_fit"],
        }
    )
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
        assert frame["assignment"].tolist() == ([0, 1] if populated else [])
        for column in ("flags", "flag_overrides"):
            assert frame[column].dtype == "uint32"
            assert frame[column].eq(0).all()
    if populated:
        source_id = candidate.crossmatches[0].catalog_idx.bytes
        assert sources.iloc[0]["source_id"] == source_id
        assert lightcurve["source_id"].tolist() == [source_id, transient.group_id.bytes]
        assert cutouts["source_id"].tolist() == lightcurve["source_id"].tolist()
        assert lightcurve.iloc[0]["flux"] == pytest.approx(42.0)
        assert lightcurve.iloc[0]["extra"] is None
        assert list(lightcurve.iloc[1]["extra"]["flags"]) == ["wide_fit"]
        assert (
            cutouts["measurement_id"].tolist() == lightcurve["measurement_id"].tolist()
        )
        assert cutouts.iloc[0]["units"] == "mJy"
