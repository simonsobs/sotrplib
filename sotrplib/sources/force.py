import itertools
from typing import List, Literal

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from structlog import get_logger
from structlog.types import FilteringBoundLogger

from sotrplib.maps.core import ProcessableMap
from sotrplib.maps.pointing import PointingModel
from sotrplib.maps.utils import sample_map
from sotrplib.maps.weights import PoorWeightsCriteria
from sotrplib.source_catalog.core import SourceCatalog
from sotrplib.sources.core import ForcedPhotometryProvider
from sotrplib.sources.forced_photometry import gaussian_fit
from sotrplib.sources.sources import MeasuredSource, RegisteredSource
from sotrplib.utils.utils import angular_separation, get_frequency, get_fwhm


class EmptyForcedPhotometry(ForcedPhotometryProvider):
    """
    Just return empty lists
    """

    def __init__(
        self,
        log: FilteringBoundLogger | None = None,
    ):
        self.log = log or get_logger()

    def force(
        self,
        input_map: ProcessableMap,
        catalogs: List[SourceCatalog],
        pointing_model: PointingModel | None = None,
    ) -> list[MeasuredSource]:
        return []


class SimpleForcedPhotometry(ForcedPhotometryProvider):
    mode: Literal["spline", "nn"]

    def __init__(
        self,
        mode: Literal["spline", "nn"],
        sources: List[RegisteredSource] = [],
        log: FilteringBoundLogger | None = None,
    ):
        self.mode = mode
        self.log = log or get_logger()

    def force(
        self,
        input_map: ProcessableMap,
        catalogs: List[SourceCatalog],
        pointing_model: PointingModel | None = None,
    ) -> list[MeasuredSource]:
        # Implement the single pixel forced photometry ("nn" is much faster than "spline")
        ## see https://github.com/simonsobs/pixell/blob/master/pixell/utils.py#L542
        out_sources = []
        source_list = list(
            itertools.chain(*[c.forced_photometry_sources(input_map) for c in catalogs])
        )
        for source in source_list:
            self.log.debug(
                "SimpleForcedPhotometry.source",
                ra=source.ra.to(u.deg),
                dec=source.dec.to(u.deg),
                crossmatch=source.crossmatches,
            )
            position = (source.dec.to_value(u.rad), source.ra.to_value(u.rad))
            flux = input_map.flux.at(np.asarray(position)[:, None], mode=self.mode)[0]
            noise = sample_map(
                input_map.flux,
                position,
                mode="spline_or_nn" if self.mode == "spline" else "nn",
                divisor=input_map.snr,
                positive=True,
            )
            out_source = MeasuredSource(
                **source.model_dump(),
                fit_method="nearest_neighbor" if self.mode == "nn" else "spline",
                instrument=input_map.instrument,
                array=input_map.array,
            )
            out_source.set_map(input_map)
            if input_map.frequency is not None:
                out_source.frequency = get_frequency(input_map.frequency)
            out_source.observation_mean_time = input_map.get_obs_time(
                SkyCoord(ra=source.ra, dec=source.dec)
            )
            out_source.flux = flux * input_map.flux_units
            out_source.err_flux = None
            if noise is not None:
                out_source.err_flux = noise * input_map.flux_units
                out_source.snr = flux / noise
            out_sources.append(out_source)
            self.log.info(
                "SimpleForcedPhotometry.source_measured",
                ra=source.ra,
                dec=source.dec,
                flux=out_source.flux,
                err_flux=out_source.err_flux,
                snr=out_source.snr,
            )
        return out_sources


class TwoDGaussianFitter(ForcedPhotometryProvider):
    mode: Literal["lmfit"] = "lmfit"
    reproject_thumbnails: bool
    thumbnail_half_width: u.Quantity
    allowable_center_offset: u.Quantity | None
    fwhm_prior_width: float | None
    position_prior_width: float | None
    goodness_of_fit_threshold: float | None
    near_source_rel_flux_limit: float | None
    min_flux: u.Quantity | None = None
    poor_weights: PoorWeightsCriteria | None = None
    wide_fit_fwhm_ratio: float | None = None
    log: FilteringBoundLogger

    def __init__(
        self,
        mode: Literal["lmfit"] = "lmfit",
        reproject_thumbnails: bool = False,
        thumbnail_half_width: u.Quantity = u.Quantity(10.0, "arcmin"),
        min_flux: u.Quantity | None = None,
        near_source_rel_flux_limit: float | None = None,
        allowable_center_offset: u.Quantity | None = None,
        fwhm_prior_width: float | None = 0.35,
        position_prior_width: float | None = 0.5,
        goodness_of_fit_threshold: float | None = None,
        poor_weights: PoorWeightsCriteria | None = None,
        wide_fit_fwhm_ratio: float | None = None,
        log: FilteringBoundLogger | None = None,
    ):
        """
        Initialize the GaussianFitter.

        Each source is fit from its catalog position (after the pointing
        correction) with a free position and shape.
        Parameters
        ----------
        mode : {"lmfit"}, optional
            The method to use for fitting the Gaussian. Currently only "lmfit" is supported.
        reproject_thumbnails : bool, optional
            Whether to reproject thumbnails before fitting (default: False).
            If False, just cuts out square in pixel space.
        thumbnail_half_width : astropy.units.Quantity, optional
            Half-width of the thumbnail cutout used for fitting (default: 10 arcmin).
        allowable_center_offset : astropy.units.Quantity | None, optional
            Maximum offset of the fit from the source position, in RA and in
            Dec (default: None). If None, use the beam FWHM.
        fwhm_prior_width : float | None, optional
            Width of a Gaussian prior on the natural log of each fitted width,
            centered on the beam FWHM (default: 0.35). If None, no prior.
        position_prior_width : float | None, optional
            Width of a Gaussian prior on the fitted position, in units of the
            beam FWHM (default: 0.5). If None, no prior.
        near_source_rel_flux_limit : float | None, optional
            Relative flux limit to exclude nearby sources (default: None).
            If another source within the thumbnail_half_width has a flux
            greater than near_source_rel_flux_limit * source.flux,
            flag the source as fitting failed.
            If None, ignore.
        goodness_of_fit_threshold : float | None, optional
            Threshold for goodness of fit to flag poor fits (default: None).
        min_flux : astropy.units.Quantity, optional
            Minimum flux required for a source to be considered (default: None).
            If None, no minimum flux is required, and all sources will be considered.
        poor_weights : PoorWeightsCriteria | None, optional
            Criteria for flagging sources on poorly-weighted regions of the map
            (default: None, no check).
        wide_fit_fwhm_ratio : float | None, optional
            A fit wider than this, in units of the beam FWHM, gets the
            wide_fit flag (default: None, no check).
        log : FilteringBoundLogger or None, optional
            Logger instance to use (default: None).
        """

        self.mode = mode
        self.reproject_thumbnails = reproject_thumbnails
        self.thumbnail_half_width = thumbnail_half_width
        self.allowable_center_offset = allowable_center_offset
        self.fwhm_prior_width = fwhm_prior_width
        self.position_prior_width = position_prior_width
        self.near_source_rel_flux_limit = near_source_rel_flux_limit
        self.goodness_of_fit_threshold = goodness_of_fit_threshold
        self.min_flux = min_flux
        self.poor_weights = poor_weights
        self.wide_fit_fwhm_ratio = wide_fit_fwhm_ratio
        self.log = log or get_logger()

    def force(
        self,
        input_map: ProcessableMap,
        catalogs: list[SourceCatalog],
        pointing_model: PointingModel | None = None,
    ) -> list[MeasuredSource]:
        source_list = list(
            itertools.chain(
                *[
                    c.forced_photometry_sources(
                        input_map, flux_lower_limit=self.min_flux
                    )
                    for c in catalogs
                ]
            )
        )
        return self.fit_sources(input_map, source_list, pointing_model)

    def fit_sources(
        self,
        input_map: ProcessableMap,
        source_list: list[RegisteredSource],
        pointing_model: PointingModel | None = None,
        *,
        show_progress: bool = True,
    ) -> list[MeasuredSource]:
        """Measure targets whose positions have already been selected."""
        fwhm = get_fwhm(
            freq=input_map.frequency,
            arr=input_map.array,
            instrument=input_map.instrument,
        )

        self.log.info(
            "TwoDGaussianFitter.force",
            mode=self.mode,
            n_sources=len(source_list),
            thumbnail_half_width=self.thumbnail_half_width,
            fwhm=fwhm,
            reproject_thumbnails=self.reproject_thumbnails,
            goodness_of_fit_threshold=self.goodness_of_fit_threshold,
            min_flux=self.min_flux,
        )

        if len(source_list) == 0:
            return []
        ## check if there are any sources within the thumbnail_half_width
        ## and above near_source_rel_flux_limit * pointing_source.flux
        has_nearby_sources = [False] * len(source_list)
        if self.near_source_rel_flux_limit is not None and len(source_list) > 1:
            all_coords = SkyCoord(
                ra=[s.ra for s in source_list], dec=[s.dec for s in source_list]
            )
            valid = (
                np.isfinite(all_coords.ra.deg)
                & np.isfinite(all_coords.dec.deg)
                & np.array([s.flux is not None for s in source_list])
            )
            valid_idx = np.where(valid)[0]
            if len(valid_idx) > 1:
                coords = all_coords[valid_idx]
                fluxes = (
                    np.array([source_list[i].flux.to_value(u.Jy) for i in valid_idx])
                    * u.Jy
                )
                nidx, ndist, _ = coords.match_to_catalog_sky(coords, nthneighbor=2)
                flagged = valid_idx[
                    (ndist <= self.thumbnail_half_width * (2**-0.5))
                    & (fluxes[nidx] >= fluxes * self.near_source_rel_flux_limit)
                ]
                for i in flagged:
                    has_nearby_sources[i] = True

        self.log.info(
            "TwoDGaussianFitter.force",
            flagged_nearby_sources=sum(has_nearby_sources),
        )

        fit_sources = gaussian_fit(
            input_map,
            source_list=source_list,
            fit_method=self.mode,
            fit_centroid=True,
            fixed_fit_on_failure=True,
            fwhm_prior_width=self.fwhm_prior_width,
            position_prior_width=self.position_prior_width,
            thumbnail_half_width=self.thumbnail_half_width,
            fwhm=fwhm,
            reproject_thumb=self.reproject_thumbnails,
            pointing_model=pointing_model,
            allowable_center_offset=self.allowable_center_offset,
            flags={"nearby_source": has_nearby_sources},
            goodness_of_fit_threshold=self.goodness_of_fit_threshold,
            poor_weights=self.poor_weights,
            wide_fit_fwhm_ratio=self.wide_fit_fwhm_ratio,
            show_progress=show_progress,
            log=self.log,
        )

        return fit_sources


class TwoDGaussianPointingFitter(ForcedPhotometryProvider):
    mode: Literal["lmfit"] = "lmfit"
    min_flux: u.Quantity
    reproject_thumbnails: bool
    thumbnail_half_width: u.Quantity
    allowable_center_offset: u.Quantity
    near_source_rel_flux_limit: float
    goodness_of_fit_threshold: float | None
    wide_fit_fwhm_ratio: float | None = None
    log: FilteringBoundLogger

    def __init__(
        self,
        mode: Literal["lmfit"] = "lmfit",
        min_flux: u.Quantity = u.Quantity(0.3, "Jy"),
        reproject_thumbnails: bool = False,
        thumbnail_half_width: u.Quantity = u.Quantity(10.0, "arcmin"),
        near_source_rel_flux_limit: float = 0.3,
        allowable_center_offset: u.Quantity = u.Quantity(3.0, "arcmin"),
        goodness_of_fit_threshold: float | None = None,
        wide_fit_fwhm_ratio: float | None = None,
        log: FilteringBoundLogger | None = None,
    ):
        """
        Initialize the TwoDGaussianPointingFitter.
        Parameters
        ----------
        mode : {"lmfit"}, optional
            The method to use for fitting the Gaussian. Currently only "lmfit" is supported.
        min_flux : astropy.units.Quantity, optional
            Minimum flux required to attempt pointing fit (default: 0.3 Jy).
        reproject_thumbnails : bool, optional
            Whether to reproject thumbnails before fitting (default: False).
            If False, just cuts out square in pixel space.
        thumbnail_half_width : astropy.units.Quantity, optional
            Half-width of the thumbnail cutout used for fitting (default: 10 arcmin).
        near_source_rel_flux_limit : float, optional
            Relative flux limit to exclude nearby sources (default: 0.3).
            If another source within the thumbnail_half_width has a flux
            greater than near_source_rel_flux_limit * pointing_source.flux,
            the pointing source is excluded from fitting.
        allowable_center_offset : astropy.units.Quantity, optional
            Maximum allowed offset from the initial guess position during Gaussian fitting (default: 3.0 arcmin).
        goodness_of_fit_threshold : float or None, optional
            Threshold for goodness of fit to flag poor fits (default: None).
        wide_fit_fwhm_ratio : float | None, optional
            A fit wider than this, in units of the beam FWHM, gets the
            wide_fit flag (default: None, no check).
        log : FilteringBoundLogger or None, optional
            Logger instance to use (default: None).
        """
        self.mode = mode
        self.min_flux = min_flux
        self.reproject_thumbnails = reproject_thumbnails
        self.thumbnail_half_width = thumbnail_half_width
        self.near_source_rel_flux_limit = near_source_rel_flux_limit
        self.allowable_center_offset = allowable_center_offset
        self.goodness_of_fit_threshold = goodness_of_fit_threshold
        self.wide_fit_fwhm_ratio = wide_fit_fwhm_ratio
        self.log = log or get_logger()

    def force(
        self,
        input_map: ProcessableMap,
        catalogs: list[SourceCatalog],
    ) -> list[MeasuredSource]:
        fwhm = get_fwhm(
            freq=input_map.frequency,
            arr=input_map.array,
            instrument=input_map.instrument,
        )
        ## get all forced photometry sources from catalogs
        source_list = list(
            itertools.chain(
                *[
                    c.forced_photometry_sources(
                        input_map, flux_lower_limit=self.min_flux
                    )
                    for c in catalogs
                ]
            )
        )
        ## select only those above min_flux for pointing fitting
        pointing_source_list = [
            source
            for source in source_list
            if (source.flux is not None) and (source.flux > self.min_flux)
        ]
        ## check if there are any pointing sources with a source within the thumbnail_half_width
        ## and above near_source_rel_flux_limit * pointing_source.flux
        has_nearby_sources = [False] * len(pointing_source_list)
        for i, pointing_source in enumerate(pointing_source_list):
            for init_source in source_list:
                if pointing_source == init_source:
                    continue
                sep = angular_separation(
                    pointing_source.ra,
                    pointing_source.dec,
                    init_source.ra,
                    init_source.dec,
                )
                if (
                    sep < self.thumbnail_half_width * (2**0.5)
                    and init_source.flux is not None
                ):
                    if (
                        init_source.flux
                        > pointing_source.flux * self.near_source_rel_flux_limit
                    ):
                        has_nearby_sources[i] = True
                        break
        pointing_source_list = [
            src
            for src, has_nearby in zip(pointing_source_list, has_nearby_sources)
            if not has_nearby
        ]
        self.log.info(
            "TwoDGaussianPointingFitter.force",
            mode=self.mode,
            n_sources=len(pointing_source_list),
            min_flux=self.min_flux,
            thumbnail_half_width=self.thumbnail_half_width,
            fwhm=fwhm,
            reproject_thumbnails=self.reproject_thumbnails,
            allowable_center_offset=self.allowable_center_offset,
            goodness_of_fit_threshold=self.goodness_of_fit_threshold,
            removed_nearby_sources=sum(has_nearby_sources),
        )
        if len(pointing_source_list) == 0:
            return []
        fit_sources = gaussian_fit(
            input_map,
            source_list=pointing_source_list,
            fit_method=self.mode,
            fit_centroid=True,
            ## This fit measures the pointing offset: no prior on the position.
            position_prior_width=None,
            thumbnail_half_width=self.thumbnail_half_width,
            fwhm=fwhm,
            reproject_thumb=self.reproject_thumbnails,
            allowable_center_offset=self.allowable_center_offset,
            goodness_of_fit_threshold=self.goodness_of_fit_threshold,
            wide_fit_fwhm_ratio=self.wide_fit_fwhm_ratio,
            log=self.log,
        )

        return fit_sources
