"""
Tests the map I/O
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import uuid7
from astropy import units as u
from astropy.time import Time, TimeDelta
from lightcurvedb.models.mapcat import (
    DepthOneCoadd,
    DepthOneToCoadd,
    PointingResidual,
    TimeDomainProcessing,
)
from lightcurvedb.models.pointing import ConstantPointingModel, PointingModelStats

from sotrplib.config.maps import InverseVarianceMapConfig, RhoKappaMapConfig
from sotrplib.handlers.basic import PipelineRunner
from sotrplib.maps.core import (
    CoaddedRhoKappaMap,
    CoaddRhoAndKappaMap,
    FluxAndSNRMap,
    IntensityAndInverseVarianceMap,
    MatchedFilteredIntensityAndInverseVarianceMap,
    RhoAndKappaMap,
)
from sotrplib.maps.database import (
    CoaddRhoKappaMapReader,
    FluxMapReader,
    IntensityMapReader,
    MapCatDatabaseReader,
    RhoKappaMapReader,
    check_if_permafailed,
    check_if_processed,
    register_coadd,
    set_processing_end,
    set_processing_start,
)
from sotrplib.utils.utils import get_fwhm


def test_basic_pipeline_rhokappa(separate_map_set_1):
    """
    Tests a complete setup of the basic pipeline run with input rho,kappa maps
    """
    paths = separate_map_set_1
    input_map = RhoKappaMapConfig(
        rho_map_path=paths["rho"],
        kappa_map_path=paths["kappa"],
        time_map_path=paths["time"],
        observation_start="2025-01-01T00:00:00Z",
        observation_end="2025-01-01T12:00:00Z",
    ).to_map()
    runner = PipelineRunner(
        map_coadder=None,
        source_catalogs=[],
        source_injector=None,
        preprocessors=None,
        pointing_provider=None,
        pointing_residual_model=None,
        postprocessors=None,
        source_simulators=None,
        forced_photometry=None,
        source_subtractor=None,
        blind_search=None,
        sifter=None,
        source_outputs=None,
        map_outputs=None,
    )

    runner.run([input_map])


def _array_attributes(input_map):
    return {k for k, v in vars(input_map).items() if isinstance(v, np.ndarray)}


def test_release_removes_arrays_and_build_reads_them_again(separate_map_set_1):
    paths = separate_map_set_1
    input_map = RhoKappaMapConfig(
        rho_map_path=paths["rho"],
        kappa_map_path=paths["kappa"],
        time_map_path=paths["time"],
        observation_start="2025-01-01T00:00:00Z",
        observation_end="2025-01-01T12:00:00Z",
    ).to_map()
    input_map.build()
    input_map.finalize()
    flux = input_map.flux.copy()
    assert _array_attributes(input_map)

    input_map.release()

    assert _array_attributes(input_map) == set()
    assert not input_map.finalized

    input_map.build()
    input_map.finalize()
    assert np.array_equal(input_map.flux, flux)


def test_release_removes_mask_from_preprocessor(separate_map_set_1):
    paths = separate_map_set_1
    input_map = RhoKappaMapConfig(
        rho_map_path=paths["rho"],
        kappa_map_path=paths["kappa"],
        time_map_path=paths["time"],
        observation_start="2025-01-01T00:00:00Z",
        observation_end="2025-01-01T12:00:00Z",
    ).to_map()
    input_map.build()
    input_map.mask = np.ones_like(input_map.rho)

    input_map.release()

    assert input_map.mask is None
    assert _array_attributes(input_map) == set()


def test_runner_releases_each_map_after_analysis(separate_map_set_1):
    paths = separate_map_set_1
    input_map = RhoKappaMapConfig(
        rho_map_path=paths["rho"],
        kappa_map_path=paths["kappa"],
        time_map_path=paths["time"],
        observation_start="2025-01-01T00:00:00Z",
        observation_end="2025-01-01T12:00:00Z",
    ).to_map()
    runner = PipelineRunner(
        map_coadder=None,
        source_catalogs=[],
        source_injector=None,
        preprocessors=None,
        pointing_provider=None,
        pointing_residual_model=None,
        postprocessors=None,
        source_simulators=None,
        forced_photometry=None,
        source_subtractor=None,
        blind_search=None,
        sifter=None,
        source_outputs=None,
        map_outputs=None,
    )

    runner.run([input_map])

    assert _array_attributes(input_map) == set()


def test_basic_pipeline_ivar(separate_map_set_1):
    """
    Tests a complete setup of the basic pipeline run with input intensity, inverse variance maps
    """
    paths = separate_map_set_1
    input_map = InverseVarianceMapConfig(
        intensity_map_path=paths["map"],
        weights_map_path=paths["ivar"],
        time_map_path=paths["time"],
        observation_start="2025-01-01T00:00:00Z",
        observation_end="2025-01-01T12:00:00Z",
    ).to_map()
    runner = PipelineRunner(
        map_coadder=None,
        source_catalogs=[],
        source_injector=None,
        preprocessors=None,
        pointing_provider=None,
        pointing_residual_model=None,
        postprocessors=None,
        source_simulators=None,
        forced_photometry=None,
        source_subtractor=None,
        blind_search=None,
        sifter=None,
        source_outputs=None,
        map_outputs=None,
    )

    runner.run([input_map])


def test_basic_pipeline_instrument(separate_map_set_1):
    """
    Tests a complete setup of the basic pipeline run with input rho,kappa maps
    """
    paths = separate_map_set_1
    input_map = RhoKappaMapConfig(
        rho_map_path=paths["rho"],
        kappa_map_path=paths["kappa"],
        time_map_path=paths["time"],
        observation_start="2025-01-01T00:00:00Z",
        observation_end="2025-01-01T12:00:00Z",
        instrument="SOSAT",
        array=None,
        frequency="f090",
    ).to_map()

    assert get_fwhm(
        arr=input_map.array, freq=input_map.frequency, instrument=input_map.instrument
    ) == get_fwhm(freq="f090", instrument="SOSAT")


# ─── abstract base ────────────────────────────────────────────────────────────


def test_cannot_instantiate_base():
    with pytest.raises(TypeError):
        MapCatDatabaseReader()


# ─── default units ────────────────────────────────────────────────────────────


def test_intensity_reader_default_units():
    assert IntensityMapReader().map_units.is_equivalent(u.K)


def test_rhokappa_reader_default_units():
    assert RhoKappaMapReader().map_units.is_equivalent(u.Jy)


def test_flux_reader_default_units():
    assert FluxMapReader().map_units.is_equivalent(u.Jy)


# ─── unit validation ──────────────────────────────────────────────────────────


def test_intensity_reader_rejects_jy():
    with pytest.raises(ValueError, match="IntensityMapReader"):
        IntensityMapReader(map_units=u.Jy)


def test_rhokappa_reader_rejects_k():
    with pytest.raises(ValueError, match="RhoKappaMapReader"):
        RhoKappaMapReader(map_units=u.K)


def test_flux_reader_rejects_k():
    with pytest.raises(ValueError, match="FluxMapReader"):
        FluxMapReader(map_units=u.K)


# ─── _build_map ───────────────────────────────────────────────────────────────


def test_intensity_build_map_type(db_result):
    with patch("sotrplib.maps.database.mapcat_settings") as settings:
        settings.depth_one_parent = Path("/")
        result = IntensityMapReader()._build_map(db_result)
    assert isinstance(result, IntensityAndInverseVarianceMap)


def test_rhokappa_build_map_type(db_result):
    with patch("sotrplib.maps.database.mapcat_settings") as settings:
        settings.depth_one_parent = Path("/")
        result = RhoKappaMapReader()._build_map(db_result)
    assert isinstance(result, RhoAndKappaMap)


def test_flux_build_map_type(db_result):
    with patch("sotrplib.maps.database.mapcat_settings") as settings:
        settings.depth_one_parent = Path("/")
        result = FluxMapReader()._build_map(db_result)
    assert isinstance(result, FluxAndSNRMap)


def test_build_map_passes_metadata(db_result):
    with patch("sotrplib.maps.database.mapcat_settings") as settings:
        settings.depth_one_parent = Path("/")
        result = IntensityMapReader(map_units=u.mK)._build_map(db_result)
    assert result.frequency == db_result.frequency
    assert result.array == db_result.tube_slot


# ─── map selection time windows ───────────────────────────────────────────────


def test_map_reader_default_is_left_bound():
    assert IntensityMapReader().time_binning == "left-bound"


@pytest.mark.parametrize(
    ("mode", "selected"),
    [
        ("loose", [True, True]),
        ("restrictive", [False, False]),
        ("left-bound", [True, False]),
        ("right-bound", [False, True]),
    ],
)
def test_reader_selects_maps_at_shared_boundary(map_catalog, db_result, mode, selected):
    boundary = Time(db_result.start_time) + TimeDelta(1800, format="sec")
    edges = [
        Time(db_result.start_time),
        boundary,
        Time(db_result.stop_time) + TimeDelta(1, format="sec"),
    ]
    selections = [
        bool(
            IntensityMapReader(
                start_time=a, end_time=b, time_binning=mode, track_processing=False
            ).map_list()
        )
        for a, b in zip(edges, edges[1:])
    ]
    assert selections == selected


def test_reader_rejects_unknown_time_binning(map_catalog):
    with pytest.raises(ValueError, match="Unknown time_binning"):
        IntensityMapReader(time_binning="bogus").map_list()


@pytest.mark.parametrize(
    ("reader_type", "map_type"),
    [
        (IntensityMapReader, IntensityAndInverseVarianceMap),
        (RhoKappaMapReader, RhoAndKappaMap),
        (FluxMapReader, FluxAndSNRMap),
    ],
)
def test_map_reader_returns_registered_map(
    map_catalog, db_result, reader_type, map_type
):
    reader = reader_type()
    maps = reader.map_list()
    assert len(maps) == 1
    assert isinstance(maps[0], map_type)
    assert maps[0].mapcat_id == db_result.map_id
    assert db_result.map_id in reader.map_ids
    assert reader.map_list() is maps
    assert list(reader) == maps


def test_cached_pointing_solution_survives_matched_filter(map_catalog, db_result):
    model = ConstantPointingModel(ra_offset=0 * u.deg, dec_offset=0 * u.deg)
    stats = PointingModelStats(
        stddev_ra_offset=3 * u.arcmin, stddev_dec_offset=0 * u.arcmin, n_sources=6
    )
    map_catalog.call(
        map_catalog.backend.maps.create,
        PointingResidual(
            map_id=db_result.map_id, residual_model=model, residual_stats=stats
        ),
    )
    (raw_map,) = IntensityMapReader().map_list()
    raw_map.build()
    filtered = MatchedFilteredIntensityAndInverseVarianceMap(
        rho=raw_map.intensity,
        kappa=raw_map.inverse_variance,
        flux_units=u.Jy,
        prefiltered_map=raw_map,
    )

    assert filtered.pointing_model == model
    assert filtered.pointing_model_stats == stats


@pytest.mark.parametrize(
    ("status", "rerun", "tracking", "selected"),
    [
        ("completed", False, True, False),
        ("completed", True, True, True),
        ("completed", False, False, True),
        ("permafail", True, True, False),
        ("permafail", True, False, False),
    ],
)
def test_map_reader_processing_policy(
    map_catalog, db_result, status, rerun, tracking, selected
):
    map_catalog.call(
        map_catalog.backend.maps.create,
        TimeDomainProcessing(map_id=db_result.map_id, processing_status=status),
    )
    results = IntensityMapReader(rerun=rerun, track_processing=tracking).map_list()
    assert bool(results) == selected
    (record,) = map_catalog.call(
        map_catalog.backend.maps.find, TimeDomainProcessing, map_id=db_result.map_id
    )
    assert record.processing_status == (
        "processing" if selected and tracking else status
    )


def test_coadd_settings_disables_processing_tracking_by_default():
    from sotrplib.config.coadd import CoaddSettings

    default = CoaddSettings.model_validate({"maps": {}})
    assert default.maps.track_processing is False
    assert default.maps.to_generator().track_processing is False

    opted_in = CoaddSettings.model_validate({"maps": {"track_processing": True}})
    assert opted_in.maps.track_processing is True


def test_mapcat_config_tracks_processing_by_default():
    from sotrplib.config.maps import MapCatDatabaseConfig

    assert MapCatDatabaseConfig().to_generator().track_processing is True


def test_map_list_limits_number_of_maps(map_catalog, db_result):
    second = db_result.model_copy(
        update={
            "map_name": "second",
            "map_id": uuid7.create(),
            "map_path": "second.fits",
        }
    )
    map_catalog.call(map_catalog.backend.maps.create, second)
    maps = IntensityMapReader(number_to_read=1).map_list()
    assert len(maps) == 1
    assert (
        len(map_catalog.call(map_catalog.backend.maps.find, TimeDomainProcessing)) == 1
    )


def test_coadd_run_marks_only_started_maps_failed(map_catalog, db_result):
    from sotrplib.coadd_cli import main
    from sotrplib.config.coadd import CoaddSettings

    incomplete = db_result.model_copy(
        update={
            "map_id": uuid7.create(),
            "map_name": "missing inverse variance",
            "map_path": "incomplete.fits",
            "ivar_path": None,
            "start_time": db_result.stop_time,
            "stop_time": db_result.stop_time + timedelta(hours=1),
        }
    )
    map_catalog.call(map_catalog.backend.maps.create, incomplete)
    config = CoaddSettings.model_validate(
        {
            "maps": {
                "map_ids": [db_result.map_id, incomplete.map_id],
                "track_processing": True,
            }
        }
    )
    with (
        patch("sotrplib.coadd_cli.parse_args"),
        patch.object(CoaddSettings, "from_file", return_value=config),
        pytest.raises(TypeError),
    ):
        main()

    statuses = map_catalog.call(map_catalog.backend.maps.find, TimeDomainProcessing)
    assert [(row.map_id, row.processing_status) for row in statuses] == [
        (db_result.map_id, "failed")
    ]


@pytest.mark.parametrize(
    ("status", "age_hours", "processed", "permafailed"),
    [
        ("completed", 4, True, False),
        ("processing", 1, True, False),
        ("processing", 3, False, False),
        ("permafail", 0, False, True),
        ("failed", 0, False, False),
    ],
)
def test_status_checks(
    map_catalog, db_result, status, age_hours, processed, permafailed
):
    map_id = db_result.map_id
    assert not check_if_processed(map_id)
    assert not check_if_permafailed(map_id)
    map_catalog.call(
        map_catalog.backend.maps.create,
        TimeDomainProcessing(
            map_id=map_id,
            processing_status=status,
            processing_start=datetime.now(UTC) - timedelta(hours=age_hours),
        ),
    )
    assert check_if_processed(map_id) is processed
    assert check_if_permafailed(map_id) is permafailed


@pytest.mark.parametrize(
    "func",
    [
        check_if_permafailed,
        check_if_processed,
        set_processing_start,
        set_processing_end,
    ],
)
def test_status_functions_reject_unknown_map_type(map_catalog, db_result, func):
    with pytest.raises(ValueError, match="Unknown map_type"):
        func(db_result.map_id, map_type="bogus")


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_processing_end_records_outcome(map_catalog, db_result, status):
    set_processing_start(db_result.map_id)
    set_processing_end(db_result.map_id, status=status)
    (row,) = map_catalog.call(
        map_catalog.backend.maps.find, TimeDomainProcessing, map_id=db_result.map_id
    )
    assert row.processing_status == status
    assert row.processing_status_id != db_result.map_id
    assert row.processing_end >= row.processing_start


def test_coadd_reader_default_units():
    assert CoaddRhoKappaMapReader().map_units.is_equivalent(u.Jy)


def test_coadd_reader_rejects_array_filter():
    with pytest.raises(ValueError, match="tube_slot"):
        CoaddRhoKappaMapReader(array="i1")


def test_register_and_read_coadd(map_catalog, db_result, tmp_path):
    parent = tmp_path / "coadds"
    second = db_result.model_copy(
        update={
            "map_name": "second",
            "map_path": "other.fits",
            "map_id": uuid7.create(),
            "tube_slot": "pa2",
        }
    )
    map_catalog.call(map_catalog.backend.maps.create, second)
    coadd = CoaddedRhoKappaMap(
        rho=None,
        kappa=None,
        frequency="f090",
        observation_start=Time(db_result.start_time),
        observation_end=Time(db_result.stop_time),
        observation_length=TimeDelta(3600, format="sec"),
    )
    paths = {
        name: parent / "run" / f"{name}.fits"
        for name in ("flux", "rho", "kappa", "time_mean")
    }
    with pytest.raises(ValueError, match="coadd inputs"):
        register_coadd(coadd, [second.map_id, uuid7.create()], "weekly", "week", paths)
    assert map_catalog.call(map_catalog.backend.maps.find, DepthOneCoadd) == []
    coadd_id = register_coadd(
        coadd, [second.map_id, db_result.map_id, second.map_id], "weekly", "week", paths
    )
    (record,) = map_catalog.call(
        map_catalog.backend.maps.find, DepthOneCoadd, coadd_id=coadd_id
    )
    assert record.map_path == "run/flux.fits"
    assert record.start_time_path is None
    assert record.end_time_path is None
    assert {
        r.map_id
        for r in map_catalog.call(
            map_catalog.backend.maps.find,
            DepthOneToCoadd,
            coadd_id=coadd_id,
        )
    } == {db_result.map_id, second.map_id}
    with pytest.raises(ValueError, match="coadd"):
        set_processing_end(coadd_id, map_type="coadd")
    assert CoaddRhoKappaMapReader(coadd_type="day").map_list() == []
    assert CoaddRhoKappaMapReader(frequency="f150").map_list() == []
    assert CoaddRhoKappaMapReader(map_ids=[db_result.map_id]).map_list() == []
    (loaded,) = CoaddRhoKappaMapReader(
        coadd_type="week", frequency="f090", map_ids=[coadd_id]
    ).map_list()
    assert isinstance(loaded, CoaddRhoAndKappaMap)
    assert loaded.mapcat_id == coadd_id
    assert loaded.array == "pa2pa5"
    assert loaded.frequency == "f090"
    assert loaded.rho_filename == paths["rho"]
    assert loaded.time_filename == paths["time_mean"]
    assert loaded.pointing_model is None
    set_processing_end(coadd_id, map_type="coadd")
    (status,) = map_catalog.call(
        map_catalog.backend.maps.find, TimeDomainProcessing, coadd_id=coadd_id
    )
    assert status.map_id is None
    assert status.processing_status == "completed"
    assert CoaddRhoKappaMapReader().map_list() == []
    assert len(CoaddRhoKappaMapReader(rerun=True).map_list()) == 1


def test_coadd_map_time_is_already_absolute():
    """
    A coadd's time map holds absolute unix times, unlike a depth-1 map's
    seconds-since-start, so adding the observation start would double it.
    """
    m = CoaddRhoAndKappaMap(
        rho_filename=Path("rho.fits"),
        kappa_filename=Path("kappa.fits"),
        start_time=Time(1_758_171_214, format="unix"),
        end_time=None,
    )
    times = np.array([0.0, 1_758_200_000.0, 1_758_700_000.0])
    m.time_first = m.time_last = m.time_mean = times.copy()
    m.add_time_offset(m.observation_start)
    np.testing.assert_array_equal(m.time_mean, times)
    assert m.observation_end == Time(1_758_700_000.0, format="unix")


def test_mapcat_config_units_default_to_reader():
    from sotrplib.config.maps import MapCatDatabaseConfig

    assert MapCatDatabaseConfig().to_generator().map_units.is_equivalent(u.K)
    assert (
        MapCatDatabaseConfig(map_type="coadd_rhokappa")
        .to_generator()
        .map_units.is_equivalent(u.Jy)
    )


def test_mapcat_config_coadd_type_only_for_coadds():
    from pydantic import ValidationError

    from sotrplib.config.maps import MapCatDatabaseConfig

    with pytest.raises(ValidationError, match="coadd_type"):
        MapCatDatabaseConfig(map_type="rhokappa", coadd_type="x")
    reader = MapCatDatabaseConfig(
        map_type="coadd_rhokappa", coadd_type="x"
    ).to_generator()
    assert isinstance(reader, CoaddRhoKappaMapReader)
    assert reader.coadd_type == "x"
