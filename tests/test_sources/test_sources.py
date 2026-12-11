"""
Testing source object generation and usage.
"""

from types import SimpleNamespace

import astropy.units as u
import pytest
import uuid7

from sotrplib.sifter.core import DefaultSifter, SimpleCatalogSifter
from sotrplib.sources.sources import (
    BaseSource,
    CrossMatch,
    MeasuredSource,
    RegisteredSource,
)


@pytest.fixture
def dummy_source():
    return BaseSource(ra=10.0 * u.deg, dec=10.0 * u.deg, flux=1.0 * u.Jy)


def test_base_source(dummy_source):
    assert dummy_source.ra == 10.0 * u.deg
    assert dummy_source.dec == 10.0 * u.deg
    assert dummy_source.flux == 1.0 * u.Jy


def test_registered_source(dummy_source):
    source = RegisteredSource(
        ra=dummy_source.ra,
        dec=dummy_source.dec,
        flux=dummy_source.flux,
        source_id="test_id",
        source_type="unknown",
    )
    assert source.source_id == "test_id"
    assert source.source_type == "unknown"
    assert source.ra == dummy_source.ra
    assert source.dec == dummy_source.dec
    assert source.flux == dummy_source.flux


def test_update_crossmatch(dummy_source):
    source = RegisteredSource(
        ra=dummy_source.ra,
        dec=dummy_source.dec,
        flux=dummy_source.flux,
        source_id="test_id",
        source_type="unknown",
    )
    assert source.source_id == "test_id"
    assert source.source_type == "unknown"
    assert source.ra == dummy_source.ra
    assert source.dec == dummy_source.dec
    assert source.flux == dummy_source.flux

    crossmatch_1 = CrossMatch(
        ra=dummy_source.ra,
        dec=dummy_source.dec,
        source_id="crossmatch_name_1",
        probability=None,
        angular_separation=0.0 * u.arcsec,
        flux=1.0 * u.Jy,
        frequency=93.1 * u.GHz,
    )
    crossmatch_2 = CrossMatch(
        ra=dummy_source.ra + 1.0 * u.arcsec,
        dec=dummy_source.dec + 1.0 * u.arcsec,
        source_id="crossmatch_name_2",
        probability=None,
        angular_separation=(2**-0.5) * u.arcsec,
        flux=2.0 * u.Jy,
        frequency=103.5 * u.GHz,
    )
    source.add_crossmatch(crossmatch_1)
    source.add_crossmatch(crossmatch_2)
    assert len(source.crossmatches) == 2
    assert source.crossmatches[0].flux == 1.0 * u.Jy
    assert source.crossmatches[1].flux == 2.0 * u.Jy
    assert source.crossmatches[0].frequency == 93.1 * u.GHz
    assert source.crossmatches[1].frequency == 103.5 * u.GHz
    assert source.crossmatches[0].source_id == "crossmatch_name_1"
    assert source.crossmatches[1].source_id == "crossmatch_name_2"


@pytest.mark.parametrize("sifter_class", [SimpleCatalogSifter, DefaultSifter])
@pytest.mark.parametrize("has_catalog_uuid", [True, False])
def test_sifter_assigns_existing_catalog_uuid(
    dummy_source, sifter_class, has_catalog_uuid
):
    catalog_key = uuid7.create() if has_catalog_uuid else "legacy-key"
    match = CrossMatch(source_id="Catalog display name", catalog_idx=catalog_key)
    catalog_source = RegisteredSource(**dummy_source.model_dump(), crossmatches=[match])
    catalog = SimpleNamespace(
        crossmatch=lambda **_: [match],
        get_sources_in_map=lambda **_: [catalog_source],
    )
    input_map = SimpleNamespace(frequency="f090", array="pa5", instrument="ACT")
    blind_id = uuid7.create()
    detection = MeasuredSource(
        **dummy_source.model_dump(),
        source_id=blind_id,
        measurement_type="blind",
        err_flux=10 * u.mJy,
        snr=100,
    )
    measurement_id = detection.measurement_id
    sifter = (
        DefaultSifter(crossmatch_with_gaia=False, crossmatch_with_million_quasar=False)
        if sifter_class is DefaultSifter
        else SimpleCatalogSifter()
    )

    result = sifter.sift([detection], [catalog], input_map)

    assert result.source_candidates == [detection]
    assert detection.source_id == (catalog_key if has_catalog_uuid else blind_id)
    assert detection.measurement_id == measurement_id
