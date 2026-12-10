"""
Dealing with sources once they've been found.
"""

import json
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.time import Time
from pixell import enmap
from structlog import get_logger
from structlog.types import FilteringBoundLogger
from uuid7 import UUID as UUID7

from sotrplib.maps.core import ProcessableMap
from sotrplib.sifter.core import SifterResult
from sotrplib.sifter.map_matching import MapMatchSummary
from sotrplib.sims.sim_sources import SimulatedSource
from sotrplib.sources.sources import CrossMatch, MeasuredSource


def catalog_id(match: CrossMatch) -> UUID:
    """Preserve catalog UUIDs and namespace other stable catalog keys."""
    key = match.catalog_idx if match.catalog_idx is not None else match.source_id
    try:
        return UUID(str(key))
    except ValueError as error:
        if match.catalog_name == "socat":
            raise ValueError(f"SOCat source {key!r} requires a UUID") from error
        if match.catalog_idx is None:
            raise ValueError(
                f"Catalog source {key!r} requires a catalog_idx"
            ) from error

        catalog_namespace = uuid5(NAMESPACE_URL, f"sotrplib:{match.catalog_name}")
        return uuid5(catalog_namespace, str(key))


def _filename_label(map_name: str | None, mapcat_id: UUID7 | None) -> str:
    """
    Prefer the human-readable map_name for filenames; fall back to the
    real mapcat_id (stringified) if a name isn't available.
    """
    return map_name if map_name is not None else str(mapcat_id)


# The power of the flux unit for each field. snr, hits and times have no
# flux unit.
_FLUX_UNIT_POWERS = {"flux": 1, "rho": -1, "kappa": -2}


def _field_unit(input_map: ProcessableMap, field_id: str) -> u.UnitBase | None:
    """Return the FITS BUNIT for `field_id` of `input_map`."""
    power = _FLUX_UNIT_POWERS.get(field_id)
    flux_units = getattr(input_map, "flux_units", None)
    if power is None or flux_units is None:
        return None
    return u.Unit(flux_units) ** power


class SourceOutput(ABC):
    @abstractmethod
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
        return


class MapOutput(ABC):
    field_ids: list[str]
    stage: Literal["filtered", "processed"] = "processed"

    @abstractmethod
    def output(self, input_map: ProcessableMap):
        """
        Output the map after postprocessing. This is for outputs that want to
        do something with the map itself, e.g. save it to disk.
        """
        return


class MapMatchOutput(ABC):
    @abstractmethod
    def output(self, summary: MapMatchSummary):
        """
        Output the result of map matching. The runner calls this one time for
        each run, after the source outputs of all the maps.
        """
        return


class JSONMapMatchOutput(MapMatchOutput):
    """
    Write the map-match summary of a run to a JSON file in `directory`.

    The name of the file is map_match_summary_<start>.json. <start> is the
    earliest start time of the maps of the run. If no map has a start time,
    <start> is the time now.

    If include_all_groups is False, the file lists only the notable groups
    (confirmed, or one detection >= high_sig, or >= min_arrays arrays). The
    file counts the other groups in n_groups_not_listed, because a low
    blind-search threshold can give many of them.
    """

    def __init__(
        self,
        directory: Path,
        include_all_groups: bool = False,
        log: FilteringBoundLogger | None = None,
    ):
        self.directory = Path(directory)
        self.include_all_groups = include_all_groups
        self.log = log or get_logger()

    def output(self, summary: MapMatchSummary) -> Path:
        start = summary.observation_start or Time.now()
        label = start.isot[:19].replace("T", "-").replace(":", "-")
        path = self.directory / f"map_match_summary_{label}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                summary.to_dict(include_all_groups=self.include_all_groups),
                indent=2,
            )
        )
        self.log.info("map_match_output.json_written", path=str(path))
        return path


class JSONSerializer(SourceOutput):
    """
    Serialize a source candidate list to a JSON file.
    """

    directory: Path

    def __init__(self, directory: Path):
        self.directory = directory

    def output(
        self,
        forced_photometry_candidates: list[MeasuredSource],
        sifter_result: SifterResult,
        map_name: str,
        mapcat_id: UUID7 | None = None,
        pointing_sources: list[MeasuredSource] = [],  # for compatibility
        injected_sources: list[SimulatedSource] = [],  # for compatibility
    ):
        filename = (
            self.directory
            / f"{Time.now().isot[:19].replace('T', '-').replace(':', '-')}.json"
        )
        with filename.open("w") as handle:
            json.dump(
                obj={
                    "forced_photometry": forced_photometry_candidates,
                    "sifted_blind_search": sifter_result,
                    "pointing_sources": pointing_sources,
                    "injected_sources": injected_sources,
                },
                fp=handle,
            )

        return


class PickleSerializer(SourceOutput):
    """
    Serialize a source candidate list to a Pickle file.
    """

    directory: Path

    def __init__(self, directory: Path):
        self.directory = directory

    def output(
        self,
        forced_photometry_candidates: list[MeasuredSource],
        sifter_result: SifterResult,
        map_name: str,
        mapcat_id: UUID7 | None = None,
        pointing_sources: list[MeasuredSource] = [],  # for compatibility
        injected_sources: list[SimulatedSource] = [],  # for compatibility
    ):
        label = _filename_label(map_name, mapcat_id)
        filename = (
            self.directory
            / f"{label}_{Time.now().isot[:19].replace('T', '-').replace(':', '-')}.pickle"
        )
        with filename.open("wb") as handle:
            pickle.dump(
                obj={
                    "map_id": mapcat_id,
                    "forced_photometry": forced_photometry_candidates,
                    "sifted_blind_search": sifter_result,
                    "pointing_sources": pointing_sources,
                    "injected_sources": injected_sources,
                },
                file=handle,
            )

        return


class CutoutImageOutput(SourceOutput):
    """
    Output cutout images around each source candidate.
    """

    directory: Path

    def __init__(self, directory: Path):
        self.directory = directory

    def output(
        self,
        forced_photometry_candidates: list[MeasuredSource],
        sifter_result: SifterResult,
        map_name: str,
        mapcat_id: UUID7 | None = None,
        pointing_sources: list[MeasuredSource] = [],  # for compatibility
        injected_sources: list[SimulatedSource] = [],  # for compatibility
    ):
        label = _filename_label(map_name, mapcat_id)
        for source in forced_photometry_candidates:
            cutout = source.thumbnail

            if cutout is None:
                continue

            filename = (
                self.directory / f"forced_photometry_{label}_{source.source_id}.png"
            )
            plt.imsave(fname=filename, arr=cutout, cmap="viridis")

        for ii, source in enumerate(
            sifter_result.source_candidates + sifter_result.transient_candidates
        ):
            cutout = source.thumbnail

            if cutout is None:
                continue

            if source.crossmatches:
                id = source.crossmatches[0].source_id
                filename = self.directory / f"blind_search_matched_{label}_{id}.png"
            else:
                filename = self.directory / f"blind_search_{label}_{ii}.png"

            plt.imsave(fname=filename, arr=cutout, cmap="viridis")

        return


class MapOutputSerializer(MapOutput):
    """
    Write map products to FITS at the configured pipeline stage.
    """

    directory: Path
    field_ids: list[str]

    def __init__(
        self,
        directory: Path,
        field_ids: list[str],
        log: FilteringBoundLogger | None = None,
        *,
        stage: Literal["filtered", "processed"] = "processed",
    ):
        self.directory = directory
        self.field_ids = field_ids
        self.log = log or get_logger()
        self.stage = stage

    def output(self, input_map: ProcessableMap) -> dict[str, Path]:
        log = self.log
        # make sure output directory exists
        self.directory.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}
        label = _filename_label(input_map.map_name, input_map.mapcat_id)
        for field_id in self.field_ids:
            if hasattr(input_map, field_id):
                map_to_save = getattr(input_map, field_id)
                if map_to_save is None:
                    log.error(
                        "MapOutputSerializer.field_is_none",
                        field_id=field_id,
                        map_name=input_map.map_name,
                    )
                    continue
                filename = self.directory / f"{label}_{field_id}.fits"
                extra = {}
                if (unit := _field_unit(input_map, field_id)) is not None:
                    extra["BUNIT"] = unit.to_string("fits")
                if self.stage == "filtered" and field_id in ("rho", "kappa"):
                    if input_map.mask is not None:
                        map_to_save = enmap.samewcs(
                            np.where(input_map.mask > 0, map_to_save, 0), map_to_save
                        )
                    temporary = filename.with_suffix(".tmp.fits")
                    enmap.write_map(str(temporary), map_to_save, extra=extra)
                    temporary.replace(filename)
                else:
                    enmap.write_map(str(filename), map_to_save, extra=extra)
                written[field_id] = filename
                log.info(
                    "MapOutputSerializer.saved_map",
                    field_id=field_id,
                    map_name=input_map.map_name,
                    filename=str(filename),
                )
            else:
                log.error(
                    "MapOutputSerializer.failed_to_load",
                    field_id=field_id,
                    map_name=input_map.map_name,
                )
        return written
