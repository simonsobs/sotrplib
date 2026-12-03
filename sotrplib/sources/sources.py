import warnings
from typing import Any, Literal, Optional

import numpy as np
import structlog
import uuid7 as uuid
from astropy import units as u
from astropydantic import AstroPydanticQuantity, AstroPydanticTime, AstroPydanticUnit
from numpydantic import NDArray
from pixell import reproject
from pydantic import (
    UUID7,
    BaseModel,
    Field,
    PrivateAttr,
    TypeAdapter,
    computed_field,
    model_validator,
)
from structlog.types import FilteringBoundLogger

from sotrplib.flags import AnyFlag, Flag, ForcedPhotometryFlag, has_flag, is_bad
from sotrplib.maps.core import ProcessableMap

_FLAG_LIST = TypeAdapter(list[AnyFlag])


class BaseSource(BaseModel):
    ra: AstroPydanticQuantity[u.deg]
    dec: AstroPydanticQuantity[u.deg]
    flux: Optional[AstroPydanticQuantity[u.mJy]] = None
    frequency: AstroPydanticQuantity[u.GHz] | None = None


class CrossMatch(BaseModel):
    """
    A single crossmatch result against a catalog entry.

    `catalog_idx` is the catalog's unique, stable identifier for the
    matched entry (e.g. a socat UUID) and should be used for any lookup
    that requires uniqueness (database joins, lightcurve linkage, etc.).
    `source_id` is not guaranteed to be unique -- for some catalogs (e.g.
    socat's SSO/monitored-source generators) it is a human-readable name
    such as "Ceres" rather than an identifier.
    """

    ra: AstroPydanticQuantity[u.deg] | None = None
    dec: AstroPydanticQuantity[u.deg] | None = None
    observation_time: AstroPydanticTime | None = None
    source_id: str | UUID7
    source_type: str | None = None
    probability: float | None = None
    angular_separation: AstroPydanticQuantity[u.deg] | None = None
    flux: AstroPydanticQuantity[u.mJy] | None = None
    err_flux: AstroPydanticQuantity[u.mJy] | None = None
    frequency: AstroPydanticQuantity[u.GHz] | None = None
    catalog_name: str | None = None
    catalog_idx: int | str | UUID7 | None = None
    alternate_names: list[str] | None = None


class RegisteredSource(BaseSource):
    """
    A registered source object which may have catalog crossmatches.
    This object has a source_id which may belong to the catalog and a source type.

    This object need not have a flux.

    Extendedness and positional uncertainty is stored if available.
    """

    source_id: str | UUID7 | None = None
    source_type: (
        Literal["extragalactic", "star", "sso", "simulated", "unknown"] | None
    ) = None

    crossmatches: list[CrossMatch] | None = None
    catalog_name: str | None = None
    alternate_names: list[str] | None = None
    extended: bool | None = None
    err_ra: AstroPydanticQuantity[u.deg] | None = None
    err_dec: AstroPydanticQuantity[u.deg] | None = None
    err_flux: AstroPydanticQuantity[u.mJy] | None = None

    observation_start_time: AstroPydanticTime | None = None
    observation_mean_time: AstroPydanticTime | None = None
    observation_end_time: AstroPydanticTime | None = None

    flags: list[AnyFlag] = Field(default_factory=list)

    _log: FilteringBoundLogger = PrivateAttr(default_factory=structlog.get_logger)

    def add_flag(self, flag: Flag) -> None:
        """Add a flag. Do nothing if a flag with the same value and detail is there."""
        if flag not in self.flags:
            self.flags.append(flag)

    def has_flag(self, value: Flag | str) -> bool:
        """True if the source has a flag with this value. Ignores ``detail``."""
        return has_flag(self.flags, value)

    def add_crossmatch(self, crossmatch: CrossMatch):
        """
        Add a crossmatch object.
        Simple wrapper to append the crossmatch to list of crossmatches.
        """
        if self.crossmatches is None:
            self.crossmatches = []
        self.crossmatches.append(crossmatch)
        self._log.info("registeredsource.added_crossmatch", crossmatch=crossmatch)

    def update_crossmatches(
        self,
        crossmatches: list[CrossMatch],
        replace: bool = False,
    ):
        """
        Update the crossmatch info.

        Need to figure out what we want to do here...

        """
        raise NotImplementedError("Haven't figured out what updating means")


class MeasuredSource(RegisteredSource):
    """
    A source object specifically for a measurement in a given map.

    Since it's being measured, it is assumed to be a RegisteredSource which
    undergoes a particular forced photometry style flux measurement.

    Simulated sources may also be stored in this class since we may wish to
    recover, or "measure", the injected parameters.

    """

    snr: float | None = None
    offset_ra: AstroPydanticQuantity[u.deg] | None = None
    offset_dec: AstroPydanticQuantity[u.deg] | None = None
    fwhm_ra: AstroPydanticQuantity[u.deg] | None = None
    fwhm_dec: AstroPydanticQuantity[u.deg] | None = None
    err_fwhm_ra: AstroPydanticQuantity[u.deg] | None = None
    err_fwhm_dec: AstroPydanticQuantity[u.deg] | None = None

    measurement_type: Literal["forced", "blind", "simulated"] = "forced"
    measurement_id: UUID7 = Field(
        default_factory=uuid.create,
        description="Unique identifier for this measurement",
    )
    frequency: AstroPydanticQuantity[u.GHz] | None = None
    instrument: str | None = None
    array: str | None = None

    map_id: UUID7 | None = None
    "mapcat identifier of the map that gave this measurement (the map_id of "
    "a depth-1 map or the coadd_id of a coadd). None if the map is not in mapcat."
    map_name: str | None = None
    "Label of the map that gave this measurement (ProcessableMap.map_name)."

    group_id: UUID7 | None = None
    "The map matcher's group of this detection. The detections of the same "
    "event in the other maps of the run have the same group_id. Set for the "
    "transient candidates of confirmed groups and for the noise candidates "
    "of groups that are not confirmed. None if the map matcher did not group "
    "this detection."
    group_rank: int | None = None
    "Rank of the group in the run. 1 is the most significant group. The "
    "confirmed groups rank first."

    fit_method: Literal[
        "lmfit_2d_gaussian",
        "nearest_neighbor",
        "spline",
        "simulated",
    ] = "lmfit_2d_gaussian"
    fit_params: dict | None = None

    thumbnail: NDArray | None = None
    thumbnail_res: AstroPydanticQuantity[u.arcmin] | None = None
    thumbnail_unit: AstroPydanticUnit | None = None
    thumbnail_source_pixel: tuple[float, float] | None = None
    "The (y, x) pixel of the source position in the thumbnail. It could be "
    "a fraction of a pixel. "
    "None if the source is at the middle of the thumbnail."

    _log: FilteringBoundLogger = PrivateAttr(default_factory=structlog.get_logger)

    @computed_field
    @property
    def fit_failed(self) -> bool:
        """True if a forced photometry flag has BAD severity."""
        return is_bad(f for f in self.flags if isinstance(f, ForcedPhotometryFlag))

    @model_validator(mode="before")
    @classmethod
    def _deprecated_fit_failed(cls, data: Any) -> Any:
        # fit_failed and fit_failure_reason are now from flags.
        if not isinstance(data, dict) or not (
            "fit_failed" in data or "fit_failure_reason" in data
        ):
            return data
        data = dict(data)
        failed = data.pop("fit_failed", False)
        reason = data.pop("fit_failure_reason", None)
        flags = _FLAG_LIST.validate_python(data.get("flags") or [])
        bad = is_bad(f for f in flags if isinstance(f, ForcedPhotometryFlag))
        if failed and not bad:
            warnings.warn(
                "MeasuredSource(fit_failed=True) is deprecated. "
                "Add a ForcedPhotometryFlag to flags.",
                DeprecationWarning,
                stacklevel=2,
            )
            flags.append(ForcedPhotometryFlag(code="fit_failed", detail=reason))
        data["flags"] = flags
        return data

    def set_map(self, input_map: ProcessableMap) -> "MeasuredSource":
        """
        Record the map that gave this measurement: set map_id and map_name.
        Returns the source.
        """
        self.map_id = input_map.mapcat_id
        try:
            self.map_name = input_map.map_name
        except (AttributeError, TypeError):
            # map_name needs the observation start time.
            self.map_name = None
        return self

    def extract_thumbnail(
        self,
        input_map: ProcessableMap,
        thumb_width: u.Quantity = 10.0 * u.arcmin,
        reproject_thumb=False,
    ):
        """
        Extract a thumbnail from the source's map.
        """
        if reproject_thumb:
            thumb = reproject.thumbnails(
                input_map.flux,
                [self.dec.to(u.rad).value, self.ra.to(u.rad).value],
                r=thumb_width.to(u.rad).value,
                res=input_map.map_resolution.to(u.rad).value,
            )
            self.thumbnail_source_pixel = None
        else:
            thumb = input_map.flux.submap(
                [
                    [
                        self.dec.to(u.rad).value - thumb_width.to(u.rad).value,
                        self.ra.to(u.rad).value - thumb_width.to(u.rad).value,
                    ],
                    [
                        self.dec.to(u.rad).value + thumb_width.to(u.rad).value,
                        self.ra.to(u.rad).value + thumb_width.to(u.rad).value,
                    ],
                ],
            )
            # A submap keeps whole map pixels, so the source is not always at
            # the middle of the thumbnail.
            source_pixel = thumb.sky2pix(
                [self.dec.to(u.rad).value, self.ra.to(u.rad).value]
            )
            self.thumbnail_source_pixel = (
                float(source_pixel[0]),
                float(source_pixel[1]),
            )

        self.thumbnail_res = (
            thumb.wcs.wcs.cdelt * u.deg
        )  ## list of two values; 0 is RA, 1 is Dec
        self.thumbnail_unit = input_map.flux_units
        self.thumbnail = np.asarray(thumb)

    def __repr__(self):
        # Use vars(self) to get all attributes except thumbnail
        attrs = {k: v for k, v in vars(self).items() if k != "thumbnail"}
        return f"{self.__class__.__name__}({attrs})"
