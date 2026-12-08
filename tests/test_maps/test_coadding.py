from unittest.mock import MagicMock

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time, TimeDelta
from pixell import enmap

from sotrplib.flags import FlagFilter, MapFlag, Severity
from sotrplib.maps.core import (
    CoaddedRhoKappaMap,
    IntensityAndInverseVarianceMap,
    RhoAndKappaMap,
)
from sotrplib.maps.map_coadding import (
    IntensityMapCoadder,
    RhoKappaMapCoadder,
    stream_coadd,
)
from sotrplib.sims import (
    source_injector,
)
from sotrplib.sims.sim_sources import FixedSimulatedSource
from sotrplib.source_catalog.core import RegisteredSource


def test_rhokappa_coadder_separate(separate_map_set_1, separate_map_set_2):
    """Test the RhoKappaMapCoadderConfig coadder."""
    map_path_1 = separate_map_set_1
    map_path_2 = separate_map_set_2

    start_time = Time("2025-10-10", format="iso")
    input_maps = [
        RhoAndKappaMap(
            rho_filename=map_path_1["rho"],
            kappa_filename=map_path_1["kappa"],
            time_filename=map_path_1["time"],
            frequency="f090",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        ),
        RhoAndKappaMap(
            rho_filename=map_path_2["rho"],
            kappa_filename=map_path_2["kappa"],
            time_filename=map_path_2["time"],
            frequency="f090",
            start_time=start_time + TimeDelta(3600, format="sec"),
            end_time=start_time + TimeDelta(7200, format="sec"),
        ),
    ]

    for i in range(len(input_maps)):
        input_maps[i].build()

    assert np.all(input_maps[0].rho != input_maps[1].rho)

    coadder = RhoKappaMapCoadder(frequencies=["f090"])
    coadded_maps = coadder.coadd(input_maps=input_maps)
    assert isinstance(coadded_maps, list)

    coadd = coadded_maps[0]
    coadd.finalize()
    # Check that the coadded map is a CoaddedRhoKappaMap

    assert coadd.flux is not None
    assert coadd.snr is not None
    assert coadd.time_mean is not None
    corners = (
        coadd.bbox
    )  # [[dec_min, ra_max], [dec_max, ra_min]] in radians (pixell east-left)
    b0, b1 = input_maps[0].bbox, input_maps[1].bbox
    assert corners[0][0] == pytest.approx(min(b0[0][0], b1[0][0]))  # dec_min
    assert corners[0][1] == pytest.approx(max(b0[0][1], b1[0][1]))  # ra_max (east edge)
    assert corners[1][0] == pytest.approx(max(b0[1][0], b1[1][0]))  # dec_max
    assert corners[1][1] == pytest.approx(min(b0[1][1], b1[1][1]))  # ra_min (west edge)
    assert np.all(coadd.hits <= 1)


def test_rhokappa_coadder_overlapping(overlapping_map_set_1, overlapping_map_set_2):
    """Test the RhoKappaMapCoadderConfig coadder."""
    map_path_1 = overlapping_map_set_1
    map_path_2 = overlapping_map_set_2

    start_time = Time("2025-10-10", format="iso")
    input_maps = [
        RhoAndKappaMap(
            rho_filename=map_path_1["rho"],
            kappa_filename=map_path_1["kappa"],
            time_filename=map_path_1["time"],
            frequency="f090",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        ),
        RhoAndKappaMap(
            rho_filename=map_path_2["rho"],
            kappa_filename=map_path_2["kappa"],
            time_filename=map_path_2["time"],
            frequency="f090",
            start_time=start_time + TimeDelta(3600, format="sec"),
            end_time=start_time + TimeDelta(7200, format="sec"),
        ),
    ]
    [input_maps[i].build() for i in range(len(input_maps))]
    assert np.all(input_maps[0].rho != input_maps[1].rho)
    coadder = RhoKappaMapCoadder(frequencies=["f090"])
    coadded_maps = coadder.coadd(input_maps=input_maps)
    coadd = coadded_maps[0]
    coadd.finalize()
    # Check that the coadded map is a CoaddedRhoKappaMap
    assert isinstance(coadded_maps, list)
    assert coadd.flux is not None
    assert coadd.snr is not None
    assert coadd.time_mean is not None
    corners = (
        coadd.bbox
    )  # [[dec_min, ra_max], [dec_max, ra_min]] in radians (pixell east-left)
    b0, b1 = input_maps[0].bbox, input_maps[1].bbox
    assert corners[0][0] == pytest.approx(min(b0[0][0], b1[0][0]))  # dec_min
    assert corners[0][1] == pytest.approx(max(b0[0][1], b1[0][1]))  # ra_max (east edge)
    assert corners[1][0] == pytest.approx(max(b0[1][0], b1[1][0]))  # dec_max
    assert corners[1][1] == pytest.approx(min(b0[1][1], b1[1][1]))  # ra_min (west edge)
    assert ~np.all(coadd.hits <= 1)


def test_coadding_with_sources_in_separate_maps(
    separate_map_set_1, separate_map_set_2, separate_source_params
):
    map_path_1 = separate_map_set_1
    map_path_2 = separate_map_set_2

    start_time = Time("2025-10-10", format="iso")
    input_maps = [
        RhoAndKappaMap(
            rho_filename=map_path_1["rho"],
            kappa_filename=map_path_1["kappa"],
            time_filename=map_path_1["time"],
            frequency="f090",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        ),
        RhoAndKappaMap(
            rho_filename=map_path_2["rho"],
            kappa_filename=map_path_2["kappa"],
            time_filename=map_path_2["time"],
            frequency="f090",
            start_time=start_time + TimeDelta(3600, format="sec"),
            end_time=start_time + TimeDelta(7200, format="sec"),
        ),
    ]

    sources = [
        RegisteredSource(
            ra=separate_source_params[s]["ra"],
            dec=separate_source_params[s]["dec"],
            frequency=90.0 * u.GHz,
            flux=separate_source_params[s]["flux"],
            source_id=f"sim-{s}",
            source_type="simulated",
            err_ra=0.0 * u.deg,
            err_dec=0.0 * u.deg,
            err_flux=0.0 * u.Jy,
        )
        for s in separate_source_params
    ]

    [input_maps[i].build() for i in range(len(input_maps))]
    assert np.all(input_maps[0].rho != input_maps[1].rho)

    simulated_sources = [
        FixedSimulatedSource(position=SkyCoord(ra=x.ra, dec=x.dec), flux=x.flux)
        for x in sources
    ]

    coadder = RhoKappaMapCoadder(frequencies=["f090"])
    coadded_maps = coadder.coadd(input_maps=input_maps)
    coadd = coadded_maps[0]
    coadd.finalize()
    injector = source_injector.PhotutilsSourceInjector()
    _, new_map = injector.inject(input_map=coadd, simulated_sources=simulated_sources)
    new_map.finalize()

    assert new_map != coadd
    assert new_map.original_map == coadd

    source_pos_1 = coadd.flux.sky2pix(
        [
            separate_source_params["source1"]["dec"].to_value(u.rad),
            separate_source_params["source1"]["ra"].to_value(u.rad),
        ]
    )
    source_pos_2 = coadd.flux.sky2pix(
        [
            separate_source_params["source2"]["dec"].to_value(u.rad),
            separate_source_params["source2"]["ra"].to_value(u.rad),
        ]
    )
    pix1 = int(source_pos_1[0]), int(source_pos_1[1])
    pix2 = int(source_pos_2[0]), int(source_pos_2[1])
    assert new_map.flux[pix1] - float(coadd.flux[pix1]) == pytest.approx(
        separate_source_params["source1"]["flux"].to_value(u.Jy), abs=0.5
    )
    assert new_map.flux[pix2] - float(coadd.flux[pix2]) == pytest.approx(
        separate_source_params["source2"]["flux"].to_value(u.Jy), abs=0.5
    )
    assert coadd.hits[pix1] == 1
    assert coadd.hits[pix2] == 1


def test_coadding_with_sources_in_overlapping_maps(
    overlapping_map_set_1, overlapping_map_set_2, overlapping_source_params
):
    map_path_1 = overlapping_map_set_1
    map_path_2 = overlapping_map_set_2

    start_time = Time("2025-10-10", format="iso")
    input_maps = [
        RhoAndKappaMap(
            rho_filename=map_path_1["rho"],
            kappa_filename=map_path_1["kappa"],
            time_filename=map_path_1["time"],
            frequency="f090",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        ),
        RhoAndKappaMap(
            rho_filename=map_path_2["rho"],
            kappa_filename=map_path_2["kappa"],
            time_filename=map_path_2["time"],
            frequency="f090",
            start_time=start_time + TimeDelta(3600, format="sec"),
            end_time=start_time + TimeDelta(7200, format="sec"),
        ),
    ]

    sources = [
        RegisteredSource(
            ra=overlapping_source_params[s]["ra"],
            dec=overlapping_source_params[s]["dec"],
            frequency=90.0 * u.GHz,
            flux=overlapping_source_params[s]["flux"],
            source_id=f"sim-{s}",
            source_type="simulated",
            err_ra=0.0 * u.deg,
            err_dec=0.0 * u.deg,
            err_flux=0.0 * u.Jy,
        )
        for s in overlapping_source_params
    ]

    [input_maps[i].build() for i in range(len(input_maps))]
    assert np.all(input_maps[0].rho != input_maps[1].rho)

    simulated_sources = [
        FixedSimulatedSource(position=SkyCoord(ra=x.ra, dec=x.dec), flux=x.flux)
        for x in sources
    ]

    coadder = RhoKappaMapCoadder(frequencies=["f090"])
    coadded_maps = coadder.coadd(input_maps=input_maps)
    coadd = coadded_maps[0]

    coadd.finalize()
    injector = source_injector.PhotutilsSourceInjector()
    _, new_map = injector.inject(input_map=coadd, simulated_sources=simulated_sources)
    new_map.finalize()

    assert new_map != coadd
    assert new_map.original_map == coadd

    source_pos_1 = coadd.flux.sky2pix(
        [
            overlapping_source_params["source1"]["dec"].to_value(u.rad),
            overlapping_source_params["source1"]["ra"].to_value(u.rad),
        ]
    )
    source_pos_2 = coadd.flux.sky2pix(
        [
            overlapping_source_params["source2"]["dec"].to_value(u.rad),
            overlapping_source_params["source2"]["ra"].to_value(u.rad),
        ]
    )
    pix1 = int(source_pos_1[0]), int(source_pos_1[1])
    pix2 = int(source_pos_2[0]), int(source_pos_2[1])
    assert new_map.flux[pix1] - float(coadd.flux[pix1]) == pytest.approx(
        overlapping_source_params["source1"]["flux"].to_value(u.Jy), abs=0.5
    )
    assert new_map.flux[pix2] - float(coadd.flux[pix2]) == pytest.approx(
        overlapping_source_params["source2"]["flux"].to_value(u.Jy), abs=0.5
    )
    assert coadd.hits[pix1] == 2
    assert coadd.hits[pix2] == 1


def test_intensity_coadder_separate(separate_map_set_1, separate_map_set_2):
    """Test the IntensityMapCoadder on non-overlapping raw intensity/ivar maps."""
    map_path_1 = separate_map_set_1
    map_path_2 = separate_map_set_2

    start_time = Time("2025-10-10", format="iso")
    input_maps = [
        IntensityAndInverseVarianceMap(
            intensity_filename=map_path_1["map"],
            inverse_variance_filename=map_path_1["ivar"],
            time_filename=map_path_1["time"],
            frequency="f090",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        ),
        IntensityAndInverseVarianceMap(
            intensity_filename=map_path_2["map"],
            inverse_variance_filename=map_path_2["ivar"],
            time_filename=map_path_2["time"],
            frequency="f090",
            start_time=start_time + TimeDelta(3600, format="sec"),
            end_time=start_time + TimeDelta(7200, format="sec"),
        ),
    ]
    for m in input_maps:
        m.build()

    coadder = IntensityMapCoadder(frequencies=["f090"])
    coadded_maps = coadder.coadd(input_maps=input_maps)
    assert isinstance(coadded_maps, list)

    coadd = coadded_maps[0]
    assert coadd.intensity is not None
    assert coadd.inverse_variance is not None
    assert np.all(np.isfinite(coadd.intensity))
    assert np.all(coadd.hits <= 1)
    corners = coadd.bbox
    b0, b1 = input_maps[0].bbox, input_maps[1].bbox
    assert corners[0][0] == pytest.approx(min(b0[0][0], b1[0][0]))
    assert corners[0][1] == pytest.approx(max(b0[0][1], b1[0][1]))
    assert corners[1][0] == pytest.approx(max(b0[1][0], b1[1][0]))
    assert corners[1][1] == pytest.approx(min(b0[1][1], b1[1][1]))


def test_intensity_coadder_overlapping(overlapping_map_set_1, overlapping_map_set_2):
    """Test the IntensityMapCoadder does an ivar-weighted mean on overlapping maps."""
    map_path_1 = overlapping_map_set_1
    map_path_2 = overlapping_map_set_2

    start_time = Time("2025-10-10", format="iso")
    input_maps = [
        IntensityAndInverseVarianceMap(
            intensity_filename=map_path_1["map"],
            inverse_variance_filename=map_path_1["ivar"],
            time_filename=map_path_1["time"],
            frequency="f090",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        ),
        IntensityAndInverseVarianceMap(
            intensity_filename=map_path_2["map"],
            inverse_variance_filename=map_path_2["ivar"],
            time_filename=map_path_2["time"],
            frequency="f090",
            start_time=start_time + TimeDelta(3600, format="sec"),
            end_time=start_time + TimeDelta(7200, format="sec"),
        ),
    ]
    for m in input_maps:
        m.build()

    coadder = IntensityMapCoadder(frequencies=["f090"])
    coadded_maps = coadder.coadd(input_maps=input_maps)
    coadd = coadded_maps[0]

    assert np.all(coadd.inverse_variance >= 0)
    assert ~np.all(coadd.hits <= 1)

    # Where both maps overlap, the coadd should equal the exact
    # inverse-variance-weighted mean of the two input pixel values.
    overlap = coadd.hits == 2
    assert np.any(overlap)
    intensity_1 = enmap.project(
        input_maps[0].intensity, coadd.intensity.shape, coadd.intensity.wcs
    )
    ivar_1 = enmap.project(
        input_maps[0].inverse_variance, coadd.intensity.shape, coadd.intensity.wcs
    )
    intensity_2 = enmap.project(
        input_maps[1].intensity, coadd.intensity.shape, coadd.intensity.wcs
    )
    ivar_2 = enmap.project(
        input_maps[1].inverse_variance, coadd.intensity.shape, coadd.intensity.wcs
    )
    expected = (intensity_1 * ivar_1 + intensity_2 * ivar_2) / (ivar_1 + ivar_2)
    np.testing.assert_allclose(coadd.intensity[overlap], expected[overlap], rtol=1e-6)
    np.testing.assert_allclose(
        coadd.inverse_variance[overlap], (ivar_1 + ivar_2)[overlap], rtol=1e-6
    )


def test_intensity_coadder_single_map(separate_map_set_1):
    """Coadding a single map should return the map unchanged (mod the wrapper class)."""
    map_path_1 = separate_map_set_1
    start_time = Time("2025-10-10", format="iso")
    input_map = IntensityAndInverseVarianceMap(
        intensity_filename=map_path_1["map"],
        inverse_variance_filename=map_path_1["ivar"],
        time_filename=map_path_1["time"],
        frequency="f090",
        start_time=start_time,
        end_time=start_time + TimeDelta(3600, format="sec"),
    )
    input_map.build()

    coadder = IntensityMapCoadder(frequencies=["f090"])
    coadd = coadder.coadd(input_maps=[input_map])[0]

    np.testing.assert_allclose(coadd.intensity, input_map.intensity)
    np.testing.assert_allclose(coadd.inverse_variance, input_map.inverse_variance)


def test_intensity_coadder_labels_combined_arrays(
    overlapping_map_set_1, overlapping_map_set_2
):
    """
    The array label of a coadd of different arrays contains each array
    (for example, "i1i6"), not only the first array.
    """
    map_path_1 = overlapping_map_set_1
    map_path_2 = overlapping_map_set_2

    start_time = Time("2025-10-10", format="iso")
    input_maps = [
        IntensityAndInverseVarianceMap(
            intensity_filename=map_path_1["map"],
            inverse_variance_filename=map_path_1["ivar"],
            time_filename=map_path_1["time"],
            frequency="f090",
            array="i6",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        ),
        IntensityAndInverseVarianceMap(
            intensity_filename=map_path_2["map"],
            inverse_variance_filename=map_path_2["ivar"],
            time_filename=map_path_2["time"],
            frequency="f090",
            array="i1",
            start_time=start_time + TimeDelta(3600, format="sec"),
            end_time=start_time + TimeDelta(7200, format="sec"),
        ),
    ]

    coadder = IntensityMapCoadder(frequencies=["f090"])
    coadd = coadder.coadd(input_maps=input_maps)[0]
    assert coadd.array == "i1i6"


def test_intensity_coadder_labels_single_array(
    overlapping_map_set_1, overlapping_map_set_2
):
    """Coadding maps that all share one array should keep that array's plain name."""
    map_path_1 = overlapping_map_set_1
    map_path_2 = overlapping_map_set_2

    start_time = Time("2025-10-10", format="iso")
    input_maps = [
        IntensityAndInverseVarianceMap(
            intensity_filename=map_path_1["map"],
            inverse_variance_filename=map_path_1["ivar"],
            time_filename=map_path_1["time"],
            frequency="f090",
            array="i6",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        ),
        IntensityAndInverseVarianceMap(
            intensity_filename=map_path_2["map"],
            inverse_variance_filename=map_path_2["ivar"],
            time_filename=map_path_2["time"],
            frequency="f090",
            array="i6",
            start_time=start_time + TimeDelta(3600, format="sec"),
            end_time=start_time + TimeDelta(7200, format="sec"),
        ),
    ]

    coadder = IntensityMapCoadder(frequencies=["f090"])
    coadd = coadder.coadd(input_maps=input_maps)[0]
    assert coadd.array == "i6"


def test_rhokappa_coadder_streaming_merge_does_not_repeat_array_tokens(
    overlapping_map_set_1, overlapping_map_set_2
):
    """
    A merge into a running coadd with a joined label (for example, "i1i3")
    gives each array only one time in the label.
    """
    start_time = Time("2025-10-10", format="iso")
    paths = [overlapping_map_set_1, overlapping_map_set_2, overlapping_map_set_1]
    arrays = ["i1", "i3", "i6"]

    coadder = RhoKappaMapCoadder(frequencies=["f090"])
    running = None
    for path, array in zip(paths, arrays):
        m = RhoAndKappaMap(
            rho_filename=path["rho"],
            kappa_filename=path["kappa"],
            time_filename=path["time"],
            frequency="f090",
            array=array,
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        )
        running = coadder.coadd_maps([m] if running is None else [running, m])

    assert running.array == "i1i3i6"


def test_intensity_coadder_time_mean_is_averaged_not_summed(tmp_path):
    """
    The time_mean of a coadd of overlapping maps is the mean with hit
    weights, not a sum.
    """
    shape, wcs = enmap.geometry(
        np.deg2rad([[-0.5, 0.5], [0.5, -0.5]]), res=np.deg2rad(0.05), proj="car"
    )
    start_time = Time("2025-10-10", format="iso")

    times = [100.0, 200.0, 300.0, 400.0, 500.0]
    input_maps = []
    for i, t in enumerate(times):
        intensity_path = tmp_path / f"map{i}_map.fits"
        ivar_path = tmp_path / f"map{i}_ivar.fits"
        time_path = tmp_path / f"map{i}_time.fits"
        enmap.ones(shape, wcs=wcs).write(intensity_path, fmt="fits")
        enmap.ones(shape, wcs=wcs).write(ivar_path, fmt="fits")
        (enmap.zeros(shape, wcs=wcs) + t).write(time_path, fmt="fits")

        input_maps.append(
            IntensityAndInverseVarianceMap(
                intensity_filename=intensity_path,
                inverse_variance_filename=ivar_path,
                time_filename=time_path,
                frequency="f090",
                start_time=start_time,
                end_time=start_time + TimeDelta(3600, format="sec"),
            )
        )

    coadder = IntensityMapCoadder(frequencies=["f090"])
    coadd = coadder.coadd(input_maps=input_maps)[0]

    # build() converts the raw (seconds-since-start) time map to absolute
    # unix time by adding observation_start; read back what each input map
    # actually ended up with rather than re-deriving that offset here.
    expected_mean = np.mean([float(m.time_mean[0, 0]) for m in input_maps])

    np.testing.assert_allclose(coadd.hits, len(times))
    np.testing.assert_allclose(coadd.time_mean, expected_mean)


# ─── stream_coadd ─────────────────────────────────────────────────────────────


def _rho_kappa_map(paths, map_id, start_time):
    m = RhoAndKappaMap(
        rho_filename=paths["rho"],
        kappa_filename=paths["kappa"],
        time_filename=paths["time"],
        frequency="f090",
        start_time=start_time,
        end_time=start_time + TimeDelta(3600, format="sec"),
    )
    m.mapcat_id = map_id
    return m


def test_stream_coadd_matches_batch_coadd(overlapping_map_set_1, overlapping_map_set_2):
    """stream_coadd() (one map at a time) must match RhoKappaMapCoadder.coadd()
    (all maps at once) exactly, for the same inputs and no preprocessing."""
    start_time = Time("2025-10-10", format="iso")
    paths = [overlapping_map_set_1, overlapping_map_set_2]

    batch_maps = [_rho_kappa_map(p, i, start_time) for i, p in enumerate(paths)]
    [m.build() for m in batch_maps]
    batch = RhoKappaMapCoadder(frequencies=["f090"]).coadd(batch_maps)[0]

    stream_maps = [_rho_kappa_map(p, i, start_time) for i, p in enumerate(paths)]
    streamed, map_ids, failed_map_ids = stream_coadd(
        maps=stream_maps,
        preprocessors=[],
        coadder=RhoKappaMapCoadder(frequencies=["f090"]),
    )

    assert map_ids == [0, 1]
    assert failed_map_ids == []
    np.testing.assert_allclose(streamed.rho, batch.rho)
    np.testing.assert_allclose(streamed.kappa, batch.kappa)
    np.testing.assert_allclose(streamed.hits, batch.hits)
    np.testing.assert_allclose(streamed.time_mean, batch.time_mean)


def test_stream_coadd_tracks_all_map_ids(separate_map_set_1):
    """
    stream_coadd() returns the map_ids of all N maps. coadd_maps() keeps
    only the mapcat_id of its base map, so stream_coadd() records them.
    """
    start_time = Time("2025-10-10", format="iso")
    maps = [
        _rho_kappa_map(separate_map_set_1, map_id, start_time)
        for map_id in [10, 20, 30, 40, 50]
    ]

    _, map_ids, _ = stream_coadd(
        maps=maps,
        preprocessors=[],
        coadder=RhoKappaMapCoadder(frequencies=["f090"]),
    )

    assert map_ids == [10, 20, 30, 40, 50]


def test_stream_coadd_skips_failing_map(overlapping_map_set_1, overlapping_map_set_2):
    """A map that errors is logged and left out; the rest still coadd, to the
    same result as if the failing map had never been read."""
    start_time = Time("2025-10-10", format="iso")
    paths = [overlapping_map_set_1, overlapping_map_set_2]

    broken = MagicMock()
    broken.mapcat_id = 99
    broken.build.side_effect = OSError("unreadable FITS")

    streamed, map_ids, failed_map_ids = stream_coadd(
        maps=[
            _rho_kappa_map(paths[0], 0, start_time),
            broken,
            _rho_kappa_map(paths[1], 1, start_time),
        ],
        preprocessors=[],
        coadder=RhoKappaMapCoadder(frequencies=["f090"]),
    )
    expected, _, _ = stream_coadd(
        maps=[_rho_kappa_map(p, i, start_time) for i, p in enumerate(paths)],
        preprocessors=[],
        coadder=RhoKappaMapCoadder(frequencies=["f090"]),
    )

    assert map_ids == [0, 1]
    assert failed_map_ids == [99]
    np.testing.assert_allclose(streamed.rho, expected.rho)
    np.testing.assert_allclose(streamed.kappa, expected.kappa)


def test_stream_coadd_all_maps_failing_returns_none():
    broken = MagicMock()
    broken.mapcat_id = 7
    broken.build.side_effect = OSError("unreadable FITS")

    coadd, map_ids, failed_map_ids = stream_coadd(
        maps=[broken],
        preprocessors=[],
        coadder=RhoKappaMapCoadder(frequencies=["f090"]),
    )
    assert coadd is None
    assert map_ids == []
    assert failed_map_ids == [7]


def test_stream_coadd_empty_input_returns_none():
    coadd, map_ids, failed_map_ids = stream_coadd(
        maps=[], preprocessors=[], coadder=RhoKappaMapCoadder(frequencies=["f090"])
    )
    assert coadd is None
    assert map_ids == []
    assert failed_map_ids == []


# ─── CoaddedRhoKappaMap ─────────────────────────────────────────────────────────


def test_coadded_rho_kappa_map_does_not_share_mutable_defaults():
    """
    Two CoaddedRhoKappaMap objects do not share the map_ids or
    input_map_times lists.
    """
    start_time = Time("2025-10-10", format="iso")
    kwargs = dict(
        rho=None,
        kappa=None,
        observation_start=start_time,
        observation_end=start_time + TimeDelta(3600, format="sec"),
        observation_length=TimeDelta(3600, format="sec"),
        frequency="f090",
    )
    a = CoaddedRhoKappaMap(**kwargs)
    b = CoaddedRhoKappaMap(**kwargs)

    a.input_map_times.append("only-in-a")
    a.map_ids.append("only-in-a")

    assert b.input_map_times == []
    assert b.map_ids == []


def test_map_type_distinguishes_depth1_maps_from_coadds(separate_map_set_1):
    """
    map_type selects the TimeDomainProcessingTable column (map_id or
    coadd_id) for the processing status functions.
    """
    start_time = Time("2025-10-10", format="iso")
    depth1_map = _rho_kappa_map(separate_map_set_1, 0, start_time)
    assert depth1_map.map_type == "depth1_map"

    coadd = CoaddedRhoKappaMap(
        rho=None,
        kappa=None,
        observation_start=start_time,
        observation_end=start_time + TimeDelta(3600, format="sec"),
        observation_length=TimeDelta(3600, format="sec"),
        frequency="f090",
    )
    assert coadd.map_type == "coadd"


@pytest.mark.parametrize("coadder_class", [IntensityMapCoadder, RhoKappaMapCoadder])
def test_single_map_coadd_flags(separate_map_set_1, coadder_class):
    start_time = Time("2025-10-10", format="iso")
    if coadder_class is IntensityMapCoadder:
        input_map = IntensityAndInverseVarianceMap(
            intensity_filename=separate_map_set_1["map"],
            inverse_variance_filename=separate_map_set_1["ivar"],
            time_filename=separate_map_set_1["time"],
            frequency="f090",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        )
    else:
        input_map = RhoAndKappaMap(
            rho_filename=separate_map_set_1["rho"],
            kappa_filename=separate_map_set_1["kappa"],
            time_filename=separate_map_set_1["time"],
            frequency="f090",
            start_time=start_time,
            end_time=start_time + TimeDelta(3600, format="sec"),
        )
    input_map.add_flag(MapFlag(code="units_from_config", detail="uK_CMB"))

    coadd = coadder_class(frequencies=["f090"]).coadd(input_maps=[input_map])[0]

    assert MapFlag(code="single_map_coadd") in coadd.flags
    ## the coadd does not get the flags of its input maps
    assert MapFlag(code="units_from_config", detail="uK_CMB") not in coadd.flags
    assert MapFlag(code="single_map_coadd") not in input_map.flags


def test_coadd_excludes_flagged_inputs(overlapping_map_set_1, overlapping_map_set_2):
    start_time = Time("2025-10-10", format="iso")
    maps = [
        _rho_kappa_map(p, i, start_time)
        for i, p in enumerate([overlapping_map_set_1, overlapping_map_set_2])
    ]
    maps[1].add_flag(MapFlag(code="no_time_offset"))
    coadder = RhoKappaMapCoadder(
        frequencies=["f090"],
        input_flag_filter=FlagFilter(exclude_flags=["map.no_time_offset"]),
    )

    coadd = coadder.coadd(maps)[0]

    assert coadd.map_ids == [0]
    assert MapFlag(code="single_map_coadd") in coadd.flags
    assert MapFlag(code="input_excluded", detail="1: map.no_time_offset") in coadd.flags
    assert not [f for f in coadd.flags if f.code == "no_time_offset"]


def test_coadd_all_inputs_excluded(separate_map_set_1):
    m = _rho_kappa_map(separate_map_set_1, 0, Time("2025-10-10", format="iso"))
    m.add_flag(MapFlag(code="no_time_offset"))
    coadder = RhoKappaMapCoadder(
        frequencies=["f090"],
        input_flag_filter=FlagFilter(exclude_flags=["map.no_time_offset"]),
    )
    assert coadder.coadd([m]) == []


def test_stream_coadd_excludes_flagged_inputs(
    overlapping_map_set_1, overlapping_map_set_2
):
    start_time = Time("2025-10-10", format="iso")
    maps = [
        _rho_kappa_map(p, i, start_time)
        for i, p in enumerate([overlapping_map_set_1, overlapping_map_set_2])
    ]
    maps[0].add_flag(MapFlag(code="no_time_offset"))

    coadd, map_ids, failed_map_ids = stream_coadd(
        maps=maps,
        preprocessors=[],
        coadder=RhoKappaMapCoadder(
            frequencies=["f090"],
            input_flag_filter=FlagFilter(exclude_flags=["map.no_time_offset"]),
        ),
    )

    assert map_ids == [1]
    ## excluded maps count as failed, so mapcat marks them failed
    assert failed_map_ids == [0]
    assert MapFlag(code="input_excluded", detail="0: map.no_time_offset") in coadd.flags


def test_stream_coadd_does_not_check_running_coadd(
    overlapping_map_set_1, overlapping_map_set_2
):
    start_time = Time("2025-10-10", format="iso")
    maps = [
        _rho_kappa_map(p, i, start_time)
        for i, p in enumerate([overlapping_map_set_1, overlapping_map_set_2])
    ]
    ## the running coadd has single_map_coadd after the first map
    coadd, map_ids, _ = stream_coadd(
        maps=maps,
        preprocessors=[],
        coadder=RhoKappaMapCoadder(
            frequencies=["f090"],
            input_flag_filter=FlagFilter(exclude_flags=["map.single_map_coadd"]),
        ),
    )
    assert map_ids == [0, 1]


def test_coadd_excludes_bad_inputs(overlapping_map_set_1, overlapping_map_set_2):
    start_time = Time("2025-10-10", format="iso")
    maps = [
        _rho_kappa_map(p, i, start_time)
        for i, p in enumerate([overlapping_map_set_1, overlapping_map_set_2])
    ]
    maps[0].add_flag(MapFlag(code="units_from_config"))  # WARNING: kept
    maps[1].add_flag(MapFlag(code="no_hits"))  # BAD: excluded
    coadder = RhoKappaMapCoadder(
        frequencies=["f090"], input_flag_filter=FlagFilter(exclude_severity="bad")
    )

    coadd = coadder.coadd(maps)[0]

    assert coadd.map_ids == [0]
    assert MapFlag(code="input_excluded", detail="1: map.no_hits") in coadd.flags


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("code", ["no_hits", "no_time_map"])
def test_coadd_filters_flags_derived_from_input_maps(
    overlapping_map_set_1, overlapping_map_set_2, tmp_path, stream, code
):
    start = Time("2025-10-10", format="iso")
    kept = _rho_kappa_map(overlapping_map_set_1, 0, start)
    excluded = _rho_kappa_map(overlapping_map_set_2, 1, start)
    if code == "no_hits":
        kappa = enmap.read_map(str(excluded.kappa_filename))
        kappa[:] = 0
        excluded.kappa_filename = tmp_path / "zero_kappa.fits"
        enmap.write_map(str(excluded.kappa_filename), kappa)
    else:
        excluded.time_filename = None
    coadder = RhoKappaMapCoadder(
        input_flag_filter=FlagFilter(exclude_flags=[f"map.{code}"])
    )

    if stream:
        coadd, ids, failed = stream_coadd([kept, excluded], [], coadder)
        assert ids == [0]
        assert failed == [1]
    else:
        coadd = coadder.coadd_maps([kept, excluded])

    assert MapFlag(code=code) in excluded.flags
    assert MapFlag(code="input_excluded", detail=f"1: map.{code}") in coadd.flags
    assert coadd.map_ids == [0]


def test_input_flag_filter_config():
    from pydantic import ValidationError

    from sotrplib.config.map_coadding import RhoKappaMapCoadderConfig

    config = RhoKappaMapCoadderConfig(
        input_flag_filter={
            "exclude_severity": "BAD",
            "exclude_flags": ["map.no_time_offset"],
        }
    )
    coadder = config.to_coadder()
    assert coadder.input_flag_filter.exclude_severity == Severity.BAD
    assert coadder.input_flag_filter.exclude_flags == ["map.no_time_offset"]
    assert RhoKappaMapCoadderConfig().to_coadder().input_flag_filter == FlagFilter()
    with pytest.raises(ValidationError):
        RhoKappaMapCoadderConfig(
            input_flag_filter={"exclude_flags": ["map.not_a_flag"]}
        )
