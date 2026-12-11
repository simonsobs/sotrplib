"""
Write direct outputs to parquet files so that they can be easily
ingested into lightcurvedb by an external process.
"""

import datetime
from collections.abc import Iterable
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import uuid7
from astropy.time import TimezoneInfo
from lightcurvedb.models import PhotometryAssignment
from structlog import get_logger
from structlog.types import FilteringBoundLogger
from uuid7 import UUID as UUID7

from sotrplib.flags import FlagFilter, flag_mask
from sotrplib.sifter.core import SifterResult
from sotrplib.sims.sim_sources import SimulatedSource
from sotrplib.sources.sources import MeasuredSource

from .core import SourceOutput, catalog_id

UTC = TimezoneInfo(tzname="utc")
SOURCE_COLUMNS = ("ra", "dec", "source_id", "name", "variable", "extra")
LIGHTCURVE_COLUMNS = (
    "ra",
    "dec",
    "ra_uncertainty",
    "dec_uncertainty",
    "source_id",
    "assignment",
    "name",
    "flux",
    "flux_err",
    "time",
    "measurement_id",
    "frequency",
    "module",
    "map_id",
    "map_type",
    "mapcat_catalog",
    "photometry_product",
    "extra",
    "flags",
    "flag_overrides",
)
CUTOUT_COLUMNS = (
    "source_id",
    "assignment",
    "measurement_id",
    "name",
    "time",
    "data",
    "units",
    "frequency",
    "module",
    "map_id",
    "flags",
    "flag_overrides",
)


def _uint32_masks(df: pd.DataFrame) -> pd.DataFrame:
    """lightcurvedb needs flags and flag_overrides as uint32, also with no rows."""
    return df.astype({"flags": "uint32", "flag_overrides": "uint32"})


def measurement_source_id(
    source: MeasuredSource,
    assignment: PhotometryAssignment = PhotometryAssignment.FORCED,
) -> UUID:
    """Use the catalog, candidate or map-match group UUID for this observation."""
    if assignment != PhotometryAssignment.NOISE:
        if source.crossmatches:
            return catalog_id(source.crossmatches[0])
        if source.group_id is not None:
            return source.group_id
    if source.source_id is not None:
        try:
            return UUID(str(source.source_id))
        except ValueError:
            pass
    if assignment == PhotometryAssignment.FORCED and source.measurement_type != "blind":
        return source.measurement_id
    # Older detections may carry a name or have no source ID.
    source.source_id = uuid7.create()
    return source.source_id


class ParquetOutput(SourceOutput):
    def __init__(
        self,
        directory: Path,
        output_source_candidates: bool = True,
        output_transient_candidates: bool = True,
        output_noise_candidates: bool = False,
        flag_filter: FlagFilter | None = None,
        log: FilteringBoundLogger | None = None,
        *,
        mapcat_catalog: str = "default",
        photometry_product: str = "forced",
        blind_photometry_product: str = "blind",
    ):
        self.directory = directory
        self.flag_filter = flag_filter or FlagFilter()
        self.output_source_candidates = output_source_candidates
        self.output_transient_candidates = output_transient_candidates
        self.output_noise_candidates = output_noise_candidates
        self.mapcat_catalog = mapcat_catalog
        self.photometry_product = photometry_product
        self.blind_photometry_product = blind_photometry_product
        self.log = log or get_logger()

    def _get_map_stub_for_filename(self, map_name: str, mapcat_id: UUID7 | None) -> str:
        """
        Get a stub for the filename based on the map name and mapcat_id.
        Prefer the human-readable map_name for filenames; fall back to the
        real mapcat_id (stringified) if a name isn't available.
        """
        if mapcat_id is not None:
            return str(mapcat_id)
        if map_name:
            return map_name

        return datetime.datetime.now().strftime("%Y%m%d%H%M%S")

    def _sources_filename(self, map_id: UUID7 | None, map_name: str) -> Path:
        name = self._get_map_stub_for_filename(map_name=map_name, mapcat_id=map_id)
        return self.directory / f"{name}_sources.parquet"

    def _lightcurve_filename(self, map_id: UUID7 | None, map_name: str) -> Path:
        name = self._get_map_stub_for_filename(map_name=map_name, mapcat_id=map_id)
        return self.directory / f"{name}_lightcurves.parquet"

    def _cutout_filename(self, map_id: UUID7 | None, map_name: str) -> Path:
        name = self._get_map_stub_for_filename(map_name=map_name, mapcat_id=map_id)
        return self.directory / f"{name}_cutouts.parquet"

    def _ancillary_sources_filename(self, map_id: UUID7 | None, map_name: str) -> Path:
        name = self._get_map_stub_for_filename(map_name=map_name, mapcat_id=map_id)
        return self.directory / f"{name}_ancillary_sources.parquet"

    def create_sources(self, measured: list[MeasuredSource]) -> pd.DataFrame:
        """
        Create a DataFrame from the measured sources.
        """

        output_data = {}

        for data in measured:
            for match in data.crossmatches or ():
                source_id = catalog_id(match)
                if source_id in output_data:
                    continue

                ra = data.ra if match.ra is None else match.ra
                dec = data.dec if match.dec is None else match.dec
                moving = (match.source_type or data.source_type) == "sso"
                output_data[source_id] = {
                    "ra": None if moving else ra.to_value("deg"),
                    "dec": None if moving else dec.to_value("deg"),
                    "source_id": source_id,
                    "name": str(match.source_id),
                    "variable": True,
                    "extra": {
                        "source_type": data.source_type,
                        "alternate_names": data.alternate_names,
                    },
                }

        return pd.DataFrame(output_data.values(), columns=SOURCE_COLUMNS)

    def create_lightcurves(
        self,
        measured: Iterable[MeasuredSource],
        map_id: UUID7 | None,
        assignments: dict[UUID, PhotometryAssignment] | None = None,
    ) -> pd.DataFrame:
        """
        Create a DataFrame of flux data from the measured sources.
        """

        output_data = []
        assignments = assignments or {}

        for data in measured:
            if data.flux is None:
                continue

            assignment = assignments.get(
                data.measurement_id, PhotometryAssignment.FORCED
            )
            extra = {"flags": [str(flag) for flag in data.flags]} if data.flags else {}
            if assignment == PhotometryAssignment.NOISE and data.crossmatches:
                extra["catalog_source_id"] = str(catalog_id(data.crossmatches[0]))
            record_id = data.map_id or map_id
            product = (
                self.photometry_product
                if assignment == PhotometryAssignment.FORCED
                else self.blind_photometry_product
            )

            output_data.append(
                {
                    "ra": data.ra.to_value("deg"),
                    "dec": data.dec.to_value("deg"),
                    "ra_uncertainty": data.err_ra.to_value("deg")
                    if data.err_ra is not None
                    else None,
                    "dec_uncertainty": data.err_dec.to_value("deg")
                    if data.err_dec is not None
                    else None,
                    "source_id": measurement_source_id(data, assignment),
                    "assignment": assignment,
                    "name": data.catalog_name,
                    "flux": data.flux.to_value("mJy"),
                    "flux_err": data.err_flux.to_value("mJy")
                    if data.err_flux is not None
                    else None,
                    "time": data.observation_mean_time.to_datetime(timezone=UTC)
                    if data.observation_mean_time is not None
                    else None,
                    "measurement_id": data.measurement_id,
                    "frequency": int(data.frequency.to_value("GHz"))
                    if data.frequency is not None
                    else None,
                    "module": data.array,
                    "map_id": record_id,
                    "map_type": (data.map_type or "depth1_map")
                    if record_id is not None
                    else None,
                    "mapcat_catalog": self.mapcat_catalog
                    if record_id is not None
                    else None,
                    "photometry_product": product if record_id is not None else None,
                    "extra": extra or None,
                    "flags": flag_mask(data.flags),
                    "flag_overrides": 0,
                }
            )

        return pd.DataFrame(output_data, columns=LIGHTCURVE_COLUMNS).astype(
            {
                "assignment": "int64",
                "frequency": "Int64",
                "flux": "float64",
                "flux_err": "float64",
            }
        )

    def sifted_sources(
        self, sifter_result: SifterResult
    ) -> Iterable[tuple[MeasuredSource, PhotometryAssignment]]:
        """Yield selected blind detections with their observation assignments."""
        selected = []
        if self.output_source_candidates:
            selected.extend(sifter_result.source_candidates)
        if self.output_transient_candidates:
            selected.extend(sifter_result.transient_candidates)

        for source in self.flag_filter.apply(selected):
            assignment = (
                PhotometryAssignment.ASSIGNED
                if source.crossmatches
                else PhotometryAssignment.UNASSIGNED
            )
            yield source, assignment

        if self.output_noise_candidates:
            for source in self.flag_filter.apply(sifter_result.noise_candidates):
                yield source, PhotometryAssignment.NOISE

    def create_sifter_lightcurves(
        self, sifter_result: SifterResult, map_id: UUID7 | None
    ) -> pd.DataFrame:
        """Create flux rows for the selected blind detections."""
        detections = list(self.sifted_sources(sifter_result))
        return self.create_lightcurves(
            (source for source, _ in detections),
            map_id,
            {source.measurement_id: assignment for source, assignment in detections},
        )

    def create_cutouts(
        self,
        measured: list[MeasuredSource],
        map_id: UUID7 | None,
        assignments: dict[UUID, PhotometryAssignment] | None = None,
    ) -> pd.DataFrame:
        """
        Create a DataFrame of cutout data from the measured sources.
        """

        output_data = []
        assignments = assignments or {}

        for data in measured:
            if data.thumbnail is None or data.flux is None:
                continue

            assignment = assignments.get(
                data.measurement_id, PhotometryAssignment.FORCED
            )
            output_data.append(
                {
                    "source_id": measurement_source_id(data, assignment),
                    "assignment": assignment,
                    "measurement_id": data.measurement_id,
                    "name": data.catalog_name,
                    "time": data.observation_mean_time.to_datetime(timezone=UTC)
                    if data.observation_mean_time is not None
                    else None,
                    "data": data.thumbnail.tolist(),
                    "units": str(data.thumbnail_unit),
                    "frequency": int(data.frequency.to_value("GHz"))
                    if data.frequency is not None
                    else None,
                    "module": data.array,
                    "map_id": data.map_id or map_id,
                    "flags": flag_mask(data.flags),
                    "flag_overrides": 0,
                }
            )

        return pd.DataFrame(output_data, columns=CUTOUT_COLUMNS).astype(
            {"assignment": "int64", "frequency": "Int64"}
        )

    def output(
        self,
        forced_photometry_candidates: list[MeasuredSource],
        sifter_result: SifterResult,
        map_name: str,
        mapcat_id: UUID7 | None = None,
        pointing_sources: list[MeasuredSource] = [],  # for compatibility
        injected_sources: list[SimulatedSource] = [],  # for compatibility
    ):
        """
        Output the source candidates somehow. We also pass the
        input map in case e.g. we wish to reconstruct thumbnails from it.
        """
        forced_photometry_candidates = self.flag_filter.apply(
            forced_photometry_candidates
        )

        detections = list(self.sifted_sources(sifter_result))
        assignments = {
            source.measurement_id: assignment for source, assignment in detections
        }
        measured = forced_photometry_candidates + [source for source, _ in detections]
        output_sources = self.create_sources(
            forced_photometry_candidates
            + [
                source
                for source, assignment in detections
                if assignment == PhotometryAssignment.ASSIGNED
            ]
        )
        output_lightcurves = self.create_lightcurves(
            measured, map_id=mapcat_id, assignments=assignments
        )
        output_cutouts = self.create_cutouts(
            measured, map_id=mapcat_id, assignments=assignments
        )

        valid = (
            output_lightcurves[["frequency", "module", "time"]].notna().all(axis=1)
            & output_lightcurves["module"].ne("")
            & np.isfinite(output_lightcurves["flux"])
            & np.isfinite(output_lightcurves["flux_err"])
        )
        rejected = output_lightcurves["map_id"].notna() & ~valid
        if rejected.any():
            dropped = output_lightcurves.loc[rejected, "measurement_id"]
            self.log.warning(
                "parquet.output.skipping_invalid_map_measurements",
                map_name=map_name,
                count=len(dropped),
            )
            output_lightcurves = output_lightcurves.loc[~rejected]
            output_cutouts = output_cutouts.loc[
                ~output_cutouts["measurement_id"].isin(dropped)
            ]

        output_sources.to_parquet(
            self._sources_filename(map_id=mapcat_id, map_name=map_name),
            index="source_id",
        )
        _uint32_masks(output_lightcurves).to_parquet(
            self._lightcurve_filename(map_id=mapcat_id, map_name=map_name),
            index="measurement_id",
        )
        _uint32_masks(output_cutouts).to_parquet(
            self._cutout_filename(map_id=mapcat_id, map_name=map_name),
            index="measurement_id",
        )

        return
