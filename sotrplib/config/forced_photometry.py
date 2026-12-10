from abc import ABC, abstractmethod
from typing import Literal

from astropy import units as u
from astropydantic import AstroPydanticQuantity
from pydantic import BaseModel
from structlog.types import FilteringBoundLogger

from sotrplib.maps.weights import PoorWeightsCriteria
from sotrplib.sources.force import (
    EmptyForcedPhotometry,
    ForcedPhotometryProvider,
    SimpleForcedPhotometry,
    TwoDGaussianFitter,
    TwoDGaussianPointingFitter,
)


class ForcedPhotometryConfig(BaseModel, ABC):
    photometry_type: str

    @abstractmethod
    def to_forced_photometry(
        self, log: FilteringBoundLogger | None = None
    ) -> ForcedPhotometryProvider:
        return


class EmptyPhotometryConfig(ForcedPhotometryConfig):
    photometry_type: Literal["empty"] = "empty"

    def to_forced_photometry(
        self, log: FilteringBoundLogger | None = None
    ) -> EmptyForcedPhotometry:
        return EmptyForcedPhotometry()


class SimpleForcedPhotometryConfig(ForcedPhotometryConfig):
    photometry_type: Literal["simple"] = "simple"
    mode: Literal["spline", "nn"]

    def to_forced_photometry(self, log=None) -> SimpleForcedPhotometry:
        return SimpleForcedPhotometry(mode=self.mode, log=log)


class LmfitGaussianFitterConfig(ForcedPhotometryConfig):
    photometry_type: Literal["lmfit"] = "lmfit"
    reproject_thumbnails: bool = False
    thumbnail_half_width: AstroPydanticQuantity[u.deg] = u.Quantity(10.0, "arcmin")
    allowable_center_offset: AstroPydanticQuantity[u.arcmin] | None = None
    fwhm_prior_width: float | None = 0.35
    position_prior_width: float | None = 0.5
    near_source_rel_flux_limit: float = 1.0
    min_flux: AstroPydanticQuantity[u.Jy] | None = None
    goodness_of_fit_threshold: float | None = None
    poor_weights: PoorWeightsCriteria | None = None
    wide_fit_fwhm_ratio: float | None = 3.0
    "A fit wider than this, in units of the beam FWHM, gets the wide_fit flag. None: no check."

    def to_forced_photometry(
        self, log: FilteringBoundLogger | None = None
    ) -> TwoDGaussianFitter:
        return TwoDGaussianFitter(
            mode="lmfit",
            reproject_thumbnails=self.reproject_thumbnails,
            thumbnail_half_width=self.thumbnail_half_width,
            allowable_center_offset=self.allowable_center_offset,
            fwhm_prior_width=self.fwhm_prior_width,
            position_prior_width=self.position_prior_width,
            near_source_rel_flux_limit=self.near_source_rel_flux_limit,
            goodness_of_fit_threshold=self.goodness_of_fit_threshold,
            min_flux=self.min_flux,
            poor_weights=self.poor_weights,
            wide_fit_fwhm_ratio=self.wide_fit_fwhm_ratio,
            log=log,
        )


class Lmfit2DGaussianPointingConfig(ForcedPhotometryConfig):
    photometry_type: Literal["lmfit_pointing"] = "lmfit_pointing"
    min_flux: AstroPydanticQuantity[u.Jy] = u.Quantity(0.3, "Jy")
    reproject_thumbnails: bool = False
    thumbnail_half_width: AstroPydanticQuantity[u.deg] = u.Quantity(10.0, "arcmin")
    allowable_center_offset: AstroPydanticQuantity[u.arcmin] = u.Quantity(3.0, "arcmin")
    near_source_rel_flux_limit: float = 0.3
    goodness_of_fit_threshold: float | None = None
    wide_fit_fwhm_ratio: float | None = 3.0
    "A fit wider than this, in units of the beam FWHM, gets the wide_fit flag. None: no check."

    def to_forced_photometry(
        self, log: FilteringBoundLogger | None = None
    ) -> TwoDGaussianPointingFitter:
        return TwoDGaussianPointingFitter(
            mode="lmfit",
            min_flux=self.min_flux,
            reproject_thumbnails=self.reproject_thumbnails,
            thumbnail_half_width=self.thumbnail_half_width,
            allowable_center_offset=self.allowable_center_offset,
            near_source_rel_flux_limit=self.near_source_rel_flux_limit,
            goodness_of_fit_threshold=self.goodness_of_fit_threshold,
            wide_fit_fwhm_ratio=self.wide_fit_fwhm_ratio,
            log=log,
        )


AllForcedPhotometryConfigTypes = (
    EmptyPhotometryConfig
    | SimpleForcedPhotometryConfig
    | LmfitGaussianFitterConfig
    | Lmfit2DGaussianPointingConfig
)
