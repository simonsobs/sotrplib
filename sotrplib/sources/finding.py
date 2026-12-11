import numpy as np
import uuid7
from astropy import units as u
from astropy.time import Time
from astropydantic import AstroPydanticQuantity
from numpydantic import NDArray
from photutils import segmentation as pseg
from pixell.enmap import ndmap
from scipy.spatial import cKDTree
from structlog import get_logger
from structlog.types import FilteringBoundLogger

from sotrplib.maps.core import ProcessableMap
from sotrplib.maps.utils import sample_map
from sotrplib.sources.sources import MeasuredSource
from sotrplib.utils.utils import SIGMA_TO_FWHM, get_frequency

"""
Source finding routines from spt3g_software.
Photutils version implemented by Melanie Archipley

"""


def get_source_sky_positions(extracted_sources, skymap):
    """
    from output of extract_sources, use xpeak and ypeak to
    convert to sky coordinates.
    """

    for f in extracted_sources:
        x, y = extracted_sources[f]["xpeak"], extracted_sources[f]["ypeak"]

        dec, ra = skymap.pix2sky(np.asarray([[y], [x]]))
        ra = u.Quantity(ra[0], "rad")
        dec = u.Quantity(dec[0], "rad")
        extracted_sources[f]["ra"] = ra % (360 * u.deg)
        extracted_sources[f]["dec"] = dec

        if "err_xpeak" in extracted_sources[f] and "err_ypeak" in extracted_sources[f]:
            dx, dy = (
                extracted_sources[f]["err_xpeak"],
                extracted_sources[f]["err_ypeak"],
            )
            ## assume flat sky
            mapres = u.Quantity(abs(skymap.wcs.wcs.cdelt[0]), "deg")
            extracted_sources[f]["err_ra"] = dx * mapres / np.cos(dec)
            extracted_sources[f]["err_dec"] = dy * mapres

    return extracted_sources


def get_source_observation_time(
    extracted_sources, timemap: ProcessableMap | NDArray = None
):
    """
    from output of extract_sources, use xpeak and ypeak to
    get the observed time given the map `timemap`.
    """
    if timemap is None:
        return extracted_sources

    for f in extracted_sources:
        x, y = (
            int(extracted_sources[f]["xpeak"]),
            int(extracted_sources[f]["ypeak"]),
        )
        if isinstance(timemap, ProcessableMap):
            t_start, t_mean, t_end = timemap.get_pixel_times((y, x))
        else:
            t_mean = Time(timemap[y, x], format="unix")
            t_start = None
            t_end = None
        # Set the extracted source times, backwards compatibility
        extracted_sources[f]["observation_mean_time"] = t_mean
        extracted_sources[f]["observation_start_time"] = t_start
        extracted_sources[f]["observation_end_time"] = t_end

    return extracted_sources


def select_isolated_peaks(
    x: np.ndarray, y: np.ndarray, radius: np.ndarray
) -> np.ndarray:
    """
    Return a boolean mask of the peaks to keep. The peaks are in priority
    order. Peak j is kept if no kept peak before it is within radius[j]
    pixels.
    """
    xy = np.column_stack([x, y])
    neighbours = cKDTree(xy).query_ball_point(xy, r=radius)
    keep = np.zeros(len(xy), dtype=bool)
    for j, nb in enumerate(neighbours):
        # Peaks after j are not kept yet, so only earlier peaks count.
        keep[j] = not keep[nb].any()
    return keep


def extract_sources(
    inmap: ProcessableMap,
    nsigma: float = 5.0,
    maprms: NDArray | float = None,
    minrad: list[AstroPydanticQuantity[u.arcmin]] = [u.Quantity(0.5, "arcmin")],
    sigma_thresh_for_minrad: list[float] = [0.0],
    pixel_mask: NDArray = None,
    log: FilteringBoundLogger | None = None,
) -> list[MeasuredSource]:
    """
    Use photutils to find sources above nsigma in a map.
    maprms can be supplied as a map or a single value.
    minrad is the minimum distance to the nearest source, in angular units.
    If multiple values are given, minrad and sigma_thresh_for_minrad should be 1:1.
    The highest significance sources should have the largest minrad (i.e. group more pixels together).
    pixel_mask can be supplied to mask out bad pixels (0=bad, 1=good).

    High snr pixels are returned by photutils and grouped into sources based on their
    significance and the minrad values.
    """
    log = log or get_logger()
    log.bind(func_name="extract_sources")

    if not inmap.finalized:
        log.error("extract_sources.map_not_finalized")
        return []

    if len(sigma_thresh_for_minrad) != len(minrad):
        log.error(
            "extract_sources.invalid_minrad",
            minrad=minrad,
            sigma_thresh_for_minrad=sigma_thresh_for_minrad,
        )
        raise ValueError(
            "If you are specifying multiple avoidance radii,"
            " please supply a threshold level for each one."
        )

    # Apply mask
    if pixel_mask is not None:
        inmap.flux *= pixel_mask
    else:
        pixel_mask = np.ones(inmap.flux.shape)
        pixel_mask[np.isnan(inmap.flux)] = 0.0
        inmap.flux *= pixel_mask
        inmap.snr *= pixel_mask

    # Get rms in map if not supplied
    if maprms is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            maprms = inmap.flux / inmap.snr
            maprms *= pixel_mask
        log.bind(map_rms="flux/snr map")
    else:
        log.bind(map_rms=maprms)

    if np.ndim(maprms) == 0:
        maprms = float(maprms)
    else:
        maprms = ndmap(maprms, inmap.flux.wcs)

    # Find peaks
    peaks = find_using_photutils(
        np.asarray(inmap.flux),
        maprms,
        nsigma=nsigma,
        minnum=2,
        log=log,
    )

    npeaks = peaks["n_detected"]
    log.info("extract_sources.n_detected", npeaks=npeaks)
    if npeaks == 0:
        return []

    # Convert minrad to pixel units
    minrad_pix = [
        mr.to(u.rad).value / inmap.map_resolution.to(u.rad).value for mr in minrad
    ]
    log.info("extract_sources.output_dict_initialized", minrad_pix=minrad_pix)

    # Assign exclusion radii per peak
    # If multiple radii are given, assign based on significance thresholds
    # (highest significance gets largest radius, start from lowest threshold)
    if len(minrad) > 1:
        minrad_pix_all = np.zeros(npeaks)
        for t, r in sorted(zip(sigma_thresh_for_minrad, minrad_pix)):
            minrad_pix_all[peaks["sigvals"] >= t] = r
    else:
        minrad_pix_all = np.full(npeaks, minrad_pix[0])

    keep = select_isolated_peaks(
        np.asarray(peaks["xcen"], dtype=float),
        np.asarray(peaks["ycen"], dtype=float),
        minrad_pix_all,
    )

    output_struct = {}
    for j in np.flatnonzero(keep):
        k = len(output_struct)
        output_struct[k] = {
            "xpeak": peaks["xcen"][j],
            "ypeak": peaks["ycen"][j],
            "peakval": peaks["maxvals"][j] * inmap.flux_units,
            "peaksig": peaks["sigvals"][j],
            "ellipticity": peaks["ellipticity"][j],
            "elongation": peaks["elongation"][j],
            "fwhm": peaks["fwhm"][j].value * inmap.map_resolution,
            "semimajor_sigma": peaks["semimajor_sigma"][j].value * inmap.map_resolution,
            "semiminor_sigma": peaks["semiminor_sigma"][j].value * inmap.map_resolution,
            "orientation": peaks["orientation"][j].value * u.deg,
            "measurement_id": str(uuid7.create()),
        }

    log.info(
        "extract_sources.output_dict_prepared",
        n_sources=len(list(output_struct.keys())),
    )

    # Post-processing
    output_struct = get_source_sky_positions(output_struct, inmap.flux)
    output_struct = get_source_observation_time(output_struct, inmap)
    output_data = convert_outstruct_to_measured_source_objects(
        output_struct, inmap, maprms=maprms
    )
    log.info("extract_sources.output_dict_finalized")

    return output_data


def convert_outstruct_to_measured_source_objects(
    output_struct: dict,
    inmap: ProcessableMap | None = None,
    *,
    maprms: ndmap | float | None = None,
) -> list[MeasuredSource]:
    """
    Convert the output dictionary from extract_sources to MeasuredSource objects.
    """
    outlist = []
    for struct in output_struct.values():
        ms = MeasuredSource(
            **struct, source_id=uuid7.create(), measurement_type="blind"
        )
        ms.frequency = get_frequency(inmap.frequency) if inmap else None
        ms.instrument = inmap.instrument if inmap else None
        ms.array = inmap.array if inmap else None
        if inmap is not None:
            ms.set_map(inmap)
        ms.flux = struct["peakval"]
        ms.err_flux = struct["peakval"] / struct["peaksig"]
        if inmap is not None:
            position = (ms.dec.to_value(u.rad), ms.ra.to_value(u.rad))
            flux = sample_map(inmap.flux, position)
            if flux is not None:
                ms.flux = flux * inmap.flux_units

            if isinstance(maprms, ndmap):
                noise = sample_map(maprms, position, mode="spline_or_nn", positive=True)
            else:
                noise = maprms
            if noise is not None and np.isfinite(noise) and noise > 0:
                ms.err_flux = noise * inmap.flux_units
        ms.snr = (ms.flux / ms.err_flux).to_value(u.dimensionless_unscaled)

        sigma_maj = struct["semimajor_sigma"]
        sigma_min = struct["semiminor_sigma"]
        theta = struct["orientation"].to(u.rad).value
        sigma_ra = np.sqrt(
            sigma_maj**2 * np.cos(theta) ** 2 + sigma_min**2 * np.sin(theta) ** 2
        )
        sigma_dec = np.sqrt(
            sigma_maj**2 * np.sin(theta) ** 2 + sigma_min**2 * np.cos(theta) ** 2
        )
        ms.err_ra = sigma_ra
        ms.err_dec = sigma_dec
        ms.fwhm_ra = SIGMA_TO_FWHM * sigma_ra
        ms.fwhm_dec = SIGMA_TO_FWHM * sigma_dec

        outlist.append(ms)

    return outlist


def find_using_photutils(
    Tmap: ndmap,
    signoise: float | ndmap = None,
    minnum: int = 2,
    nsigma: float = 5.0,
    log=None,
):
    """
    Written to take same inputs and return outputs in the same format as the
    function ``find_groups``.  Utilizing astropy.photutils, one can deblend
    sources close to each other.  Exactly how the deblending is done uses the
    default arguments of the package, influenced by SExtractor.

    From ``find_groups``: given a 2d array (a map), will find groups of elements
    (pixels) that are spatially associated (sources).

    Arguments
    ---------
    Tmap: enamp.ndmap
        Intensity map.
    signoise : float or enmap.ndmap
        Noise in the map, can be float or enmap.ndmap of same shape as Tmap.
    offset : float
        Zero point of map.
    minnum : int
        Minimum number of pixels needed to form a group.
    nsigma : float
        Required detection threshold for a group.

    Returns
    -------
    Dictionary with following keys:
        * maxvals - array of heights (in map units) of found objects.
        * sigvals - array of heights (in significance units) of found objects.
        * xcen - array of x-location of group centers. From the documentation,
          the "centroid is computed as the center of mass of the unmasked pixels
          within the source segment."
        * ycen - array of Y-location of group centers.
        * semimajor_sigma, semiminor_sigma - sigma in major and minor axes of 2D gauss fit.
        * orientation - The angle between the x axis and the semimajor axis.
                        The angle increases in the counter-clockwise direction.
        * n_detected - Number of detected sources.

    The keys below are outputs of the astropy source finding functionality,
    being used to test if any of them indicate extendedness of a source.
        * ellipticity
        * elongation
        * fwhm - units of pixels. From the documentation, "circularized FWHM of
          2D Gaussian function with same second order moments as the source."
        * kron_aperture
        * kron_flux - Parameter requires that Tmap already be in units of mJy.
        * kron_fluxerr - Parameter requires that Tmap already be in units of mJy.
        * kron_radius - units of pixels.

    Function written by Melanie Archipley, adapted by AF Jan 2025
    """
    log.bind(func_name="find_using_photutils")
    default_keys = {
        "maxvals": "max_value",
        "xcen": "xcentroid",
        "ycen": "ycentroid",
        "sigvals": None,
        "n_detected": None,
    }

    extra_keys = [
        "ellipticity",
        "elongation",
        "fwhm",
        "semimajor_sigma",
        "semiminor_sigma",
        "orientation",
        "covar_sigx2",
        "covar_sigy2",
        "covar_sigxy",
        "kron_aperture",
        "kron_flux",
        "kron_fluxerr",
        "kron_radius",
    ]

    groups = {k: 0 for k in list(default_keys) + extra_keys}
    log.info("find_using_photutils.start")
    ## convert ndmap to 2D numpy array for photutils
    Tmap = np.asarray(Tmap)
    assert len(Tmap.shape) == 2
    if isinstance(signoise, ndmap):
        signoise = np.asarray(signoise)
        assert signoise.shape == Tmap.shape

    img = pseg.detect_sources(Tmap, threshold=nsigma * signoise, npixels=minnum)
    if img is None:
        return groups

    img = pseg.deblend_sources(Tmap, img, npixels=minnum)
    if img is None:
        return groups

    cat = pseg.SourceCatalog(
        Tmap,
        img,
        error=np.broadcast_to(signoise, Tmap.shape),
        apermask_method="correct",
        kron_params=(2.5, 1.0),
    )

    # convert catalog to table
    columns = [v for _, v in default_keys.items() if v] + extra_keys
    tbl = cat.to_table(columns=columns)

    # rename keys to match find_groups output
    for k, v in default_keys.items():
        if v is not None:
            tbl.rename_column(v, k)

    ## photutils seems to return nan sometimes
    mask = ~np.isnan(tbl["xcen"]) & ~np.isnan(tbl["ycen"])
    # only compute indices for valid entries
    tbl = tbl[mask]
    ix, iy = [np.floor(tbl[k] + 0.5).astype(int) for k in ("xcen", "ycen")]
    pixel_noise = signoise if np.ndim(signoise) == 0 else signoise[iy, ix]
    tbl["sigvals"] = Tmap[iy, ix] / pixel_noise
    ## ignore nan or inf significance
    tbl = tbl[np.isfinite(tbl["sigvals"])]
    tbl.sort("sigvals", reverse=True)

    # populate output dictionary
    groups["n_detected"] = len(tbl)
    for k in groups:
        if k in tbl.columns:
            groups[k] = tbl[k]
    log.info("find_using_photutils.end")

    return groups


def mask_sources_outside_map(sourcecat, maskmap: ndmap):
    """
    Determines if source is inside mask or observed region

    Args:
        sourcecat: source catalog, need keys RADeg, decDeg
        maskmap: ndmap of mask (zero masked, one not masked)
                 or weights map which will be zero or nan elsewhere.

    Returns:
        mask column for sources, 1 observed, 0 not observed or outside map
    """
    from pixell.enmap import sky2pix

    # Check if sources are in mask
    coords_rad = np.deg2rad(np.array([sourcecat["decDeg"], sourcecat["RADeg"]]))
    ypix, xpix = sky2pix(maskmap.shape, maskmap.wcs, coords_rad)
    mask = np.zeros(len(ypix))
    for i, (x, y) in enumerate(zip(xpix.astype(int), ypix.astype(int))):
        if x < 0 or y < 0:
            m = 0
        else:
            try:
                m = np.nan_to_num(maskmap[y, x])  # lookup mask value
            except IndexError:
                m = 0
        mask[i] = m
    # Convert to binary
    ## if non-observed regions are nan, ignore those as well
    mask[np.abs(mask) > 1e-8] = 1
    # switch 0 and 1
    mask = mask.astype("bool")

    return mask


def get_ps_inmap(imap: np.ndarray, sourcecat, fluxlim: bool = None):
    """
    get point sources in map

    Args:
        imap:ndmap to get point sources in
        sourcecat:source catalog
        fluxlim:flux limit in mJy

    Returns:
        sourcecat with sources in map
    """
    from pixell.enmap import sky2pix

    if fluxlim:
        sourcecat = sourcecat[sourcecat["fluxJy"] > fluxlim / 1000.0]
    # convert ra to -180 to 180
    sourcecat["RADeg"] = np.where(
        sourcecat["RADeg"] > 180, sourcecat["RADeg"] - 360, sourcecat["RADeg"]
    )

    sourcecat_coords = sky2pix(
        imap.shape,
        imap.wcs,
        np.array([np.deg2rad(sourcecat["decDeg"]), np.deg2rad(sourcecat["RADeg"])]),
    )
    sourcecat = sourcecat[
        (sourcecat_coords[0] > 0)
        & (sourcecat_coords[0] < imap.shape[0])
        & (sourcecat_coords[1] > 0)
        & (sourcecat_coords[1] < imap.shape[1])
    ]

    return sourcecat
