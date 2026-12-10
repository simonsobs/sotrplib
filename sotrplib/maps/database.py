"""
Read maps from the map tracking database.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from datetime import timezone
from pathlib import Path
from typing import Any, cast

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time, TimeDelta
from lightcurvedb.models.mapcat import (
    DepthOneCoadd,
    DepthOneMap,
    DepthOneToCoadd,
    PointingResidual,
    TimeDomainProcessing,
    dec_to_index,
    ra_to_index,
)
from lightcurvedb.models.pointing import PointingModel, PointingModelStats
from lightcurvedb.storage.prototype.maps import ProvidesMapStorage, TimeBinning
from lightcurvedb.toolkit.maps.settings import settings as mapcat_settings
from structlog import get_logger
from structlog.types import FilteringBoundLogger
from uuid7 import UUID as UUID7

from sotrplib.sources.sources import RegisteredSource

from .core import (
    CoaddedRhoKappaMap,
    CoaddRhoAndKappaMap,
    FluxAndSNRMap,
    IntensityAndInverseVarianceMap,
    MapCatMapType,
    ProcessableMap,
    RhoAndKappaMap,
)


class MapCatDatabaseReader(ABC):
    """
    Base reader for maps from the map tracking database. Note that the
    database connection is configured through the map catalog library itself.

    Default is to read all arrays and frequencies for the past 1 day
    by setting start_time to 1 day ago and end_time to now.

    The constructor's map_ids filter is kept in requested_map_ids. The reader's
    map_ids lists the accepted maps, including those accepted before a read failed.
    """

    instrument: str | None = None
    frequency: str | None = None
    array: str | None = None
    number_to_read: int | None = 1
    start_time: Time | None = None
    end_time: Time | None = None
    map_ids: list[UUID7]
    sources: list[RegisteredSource]
    sky_box: tuple[SkyCoord, SkyCoord] | None = None
    intensity_units: u.Unit = u.Unit("K")
    rerun: bool = False
    track_processing: bool = True
    time_binning: TimeBinning = "loose"
    log: FilteringBoundLogger
    default_map_units: u.Unit
    _valid_unit_equivalent: u.Unit
    record_type: type[DepthOneMap | DepthOneCoadd]
    coadd_type: str | None = None

    def __init__(
        self,
        number_to_read: int | None = None,
        start_time: Time | None = None,
        end_time: Time | None = None,
        map_ids: list[UUID7] | None = None,
        sources: list[RegisteredSource] | None = None,
        frequency: str | None = None,
        array: str | None = None,
        instrument: str | None = None,
        sky_box: tuple[SkyCoord, SkyCoord] | None = None,
        map_units: u.Unit | None = None,
        rerun: bool = False,
        rerun_pointing_model: bool = False,
        track_processing: bool = True,
        stale_processing_time: TimeDelta = TimeDelta(2 * 3600, format="sec"),
        time_binning: TimeBinning = "left-bound",
        log: FilteringBoundLogger | None = None,
    ):
        self.number_to_read = number_to_read
        self.start_time = start_time
        self.end_time = end_time
        self.time_binning = time_binning
        self.requested_map_ids = map_ids or []
        self.map_ids = []
        self.sources = sources or []
        self.frequency = frequency
        self.array = array
        self.instrument = instrument
        self.map_units = map_units if map_units is not None else self.default_map_units
        self.sky_box = sky_box
        self.rerun = rerun
        self.rerun_pointing_model = rerun_pointing_model
        # Tracking starts processing for selected maps. All readers skip permafail.
        self.track_processing = track_processing
        self._map_list: list[ProcessableMap] | None = None
        self.stale_processing_time = stale_processing_time
        self.log = log or get_logger()
        self._validate_units()

    def _validate_units(self):
        if not self.map_units.is_equivalent(self._valid_unit_equivalent):
            raise ValueError(
                f"map_units must be equivalent to {self._valid_unit_equivalent} for "
                f"{type(self).__name__}, got {self.map_units}"
            )

    @abstractmethod
    def _build_map(
        self, result: Any, *, tube_slots: Sequence[str] = ()
    ) -> ProcessableMap:
        """Build a processing input from an instance of this reader's record_type."""

    def build_map_from_record(
        self, row: DepthOneMap | DepthOneCoadd, *, tube_slots: Sequence[str] = ()
    ) -> ProcessableMap:
        """Create a map input without reading files or changing processing status."""
        item = self._build_map(row, tube_slots=tube_slots)
        item.mapcat_id = row.map_id if isinstance(row, DepthOneMap) else row.coadd_id
        return item

    def map_list(self) -> list[ProcessableMap]:
        if self._map_list is not None:
            return self._map_list
        client = mapcat_settings.client
        self._map_list = client.call(self.read_maps, client.backend.maps)
        return self._map_list

    async def read_maps(self, storage: ProvidesMapStorage) -> list[ProcessableMap]:
        """Select eligible maps and record their start times when tracking is enabled."""
        self.map_ids.clear()
        tiles = {
            tile
            for source in self.sources
            for tile in sky_coverage_tiles(
                source.ra.to_value(u.deg), source.dec.to_value(u.deg)
            )
        }

        results = await storage.select_maps(
            self.record_type,
            frequency=self.frequency,
            tube_slot=self.array,
            coadd_type=self.coadd_type,
            ids=self.requested_map_ids,
            start=self.start_time.utc.to_datetime(timezone.utc)
            if self.start_time is not None
            else None,
            end=self.end_time.utc.to_datetime(timezone.utc)
            if self.end_time is not None
            else None,
            time_binning=self.time_binning,
            tiles=sorted(tiles),
        )
        self.log.info("MapCatDatabaseReader.found_maps", number_found=len(results))
        maps: list[ProcessableMap] = []
        for row in results:
            if self.number_to_read is not None and len(maps) >= self.number_to_read:
                break
            if isinstance(row, DepthOneMap):
                map_id = row.map_id
                key = {"map_id": map_id}
            else:
                map_id = row.coadd_id
                key = {"coadd_id": map_id}
            statuses = cast(
                list[TimeDomainProcessing],
                await storage.find(TimeDomainProcessing, **key),
            )
            status = statuses[0] if statuses else None
            if status and status.processing_status == "permafail":
                continue
            if (
                self.track_processing
                and not self.rerun
                and already_processed(status, stale_limit=self.stale_processing_time)
            ):
                continue
            tube_slots = (
                await storage.coadd_tube_slots(map_id)
                if isinstance(row, DepthOneCoadd)
                else ()
            )
            item = self.build_map_from_record(row, tube_slots=tube_slots)
            item._parent_database = mapcat_settings.database_name
            item.pointing_model = None
            if isinstance(row, DepthOneMap) and not self.rerun_pointing_model:
                fits = cast(
                    list[PointingResidual],
                    await storage.find(PointingResidual, map_id=map_id),
                )
                if fits:
                    item.pointing_model = fits[0].residual_model
                    item.pointing_model_stats = fits[0].residual_stats
            if self.track_processing:
                await start_processing(storage, key, status)
                item._track_processing = True
            self.map_ids.append(map_id)
            maps.append(item)
        return maps

    def __iter__(self) -> Iterator[ProcessableMap]:
        return iter(self.map_list())


class IntensityMapReader(MapCatDatabaseReader):
    """Reader for intensity maps, yielding IntensityAndInverseVarianceMap objects."""

    default_map_units = u.Unit("K")
    _valid_unit_equivalent = u.K
    record_type = DepthOneMap

    def _build_map(
        self, result: DepthOneMap, *, tube_slots: Sequence[str] = ()
    ) -> IntensityAndInverseVarianceMap:
        mean_time_path = result.mean_time_path
        if mean_time_path is None:
            mean_time_path = result.map_path.removesuffix("_map.fits") + "_time.fits"

        return IntensityAndInverseVarianceMap(
            intensity_filename=mapcat_settings.depth_one_parent / result.map_path,
            inverse_variance_filename=mapcat_settings.depth_one_parent
            / result.ivar_path,
            time_filename=mapcat_settings.depth_one_parent / mean_time_path,
            start_time=Time(result.start_time),
            end_time=Time(result.stop_time),
            sky_box=self.sky_box,
            intensity_units=self.map_units,
            frequency=result.frequency,
            array=result.tube_slot,
            instrument=self.instrument,
            log=self.log,
        )


class RhoKappaMapReader(MapCatDatabaseReader):
    """Reader for rho/kappa maps, yielding RhoAndKappaMap objects."""

    default_map_units = u.Unit("Jy")
    _valid_unit_equivalent = u.Jy
    record_type = DepthOneMap

    def _build_map(
        self, result: DepthOneMap, *, tube_slots: Sequence[str] = ()
    ) -> RhoAndKappaMap:
        return RhoAndKappaMap(
            rho_filename=mapcat_settings.depth_one_parent / result.rho_path,
            kappa_filename=mapcat_settings.depth_one_parent / result.kappa_path,
            time_filename=(
                mapcat_settings.depth_one_parent / result.mean_time_path
                if result.mean_time_path is not None
                else None
            ),
            start_time=Time(result.start_time),
            end_time=Time(result.stop_time),
            sky_box=self.sky_box,
            flux_units=self.map_units,
            frequency=result.frequency,
            array=result.tube_slot,
            instrument=self.instrument,
            log=self.log,
        )


class FluxMapReader(MapCatDatabaseReader):
    """Reader for flux/SNR maps, yielding FluxAndSNRMap objects."""

    default_map_units = u.Unit("Jy")
    _valid_unit_equivalent = u.Jy
    record_type = DepthOneMap

    def _build_map(
        self, result: DepthOneMap, *, tube_slots: Sequence[str] = ()
    ) -> FluxAndSNRMap:
        return FluxAndSNRMap(
            flux_filename=mapcat_settings.depth_one_parent / result.flux_path,
            snr_filename=mapcat_settings.depth_one_parent / result.snr_path,
            time_filename=mapcat_settings.depth_one_parent / result.mean_time_path,
            start_time=Time(result.start_time),
            end_time=Time(result.stop_time),
            sky_box=self.sky_box,
            flux_units=self.map_units,
            frequency=result.frequency,
            array=result.tube_slot,
            instrument=self.instrument,
            log=self.log,
        )


class CoaddRhoKappaMapReader(MapCatDatabaseReader):
    """
    Read registered coadds from the depth_one_coadds table in mapcat. Give a
    CoaddRhoAndKappaMap for each coadd.

    - Paths are relative to MAPCAT_DEPTH_ONE_COADD_PARENT.
    - The filters are frequency, time window, `map_ids` (coadd_ids) and
      `coadd_type`. The `array` and `sources` filters are not available.
    - `array` comes from the tube_slots of the linked depth-1 maps.

    See docs/coadding/analyze_coadds.md.
    """

    default_map_units = u.Unit("Jy")
    _valid_unit_equivalent = u.Jy
    record_type = DepthOneCoadd

    def __init__(self, *args, coadd_type: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.coadd_type = coadd_type
        if self.array is not None:
            raise ValueError(
                "CoaddRhoKappaMapReader can't filter by array: coadds have no "
                "tube_slot. Filter by frequency, time, coadd_type or map_ids."
            )
        if self.sources:
            raise ValueError(
                "CoaddRhoKappaMapReader can't filter by sources: coadds have no "
                "sky-coverage rows."
            )

    def _build_map(
        self, result: DepthOneCoadd, *, tube_slots: Sequence[str] = ()
    ) -> CoaddRhoAndKappaMap:
        coadd_parent = mapcat_settings.depth_one_coadd_parent
        return CoaddRhoAndKappaMap(
            rho_filename=coadd_parent / result.rho_path,
            kappa_filename=coadd_parent / result.kappa_path,
            time_filename=(
                coadd_parent / result.mean_time_path if result.mean_time_path else None
            ),
            start_time=Time(result.start_time),
            end_time=Time(result.stop_time),
            sky_box=self.sky_box,
            flux_units=self.map_units,
            frequency=result.frequency,
            array="".join(sorted(tube_slots)) or None,
            instrument=self.instrument,
            log=self.log,
        )


def processing_key(map_type: MapCatMapType, mapcat_id: UUID7) -> dict[str, UUID7]:
    if map_type == "depth1_map":
        return {"map_id": mapcat_id}
    if map_type == "coadd":
        return {"coadd_id": mapcat_id}
    raise ValueError(
        f"Unknown map_type {map_type!r}; expected 'depth1_map' or 'coadd'."
    )


def check_if_permafailed(
    mapcat_id: UUID7, *, map_type: MapCatMapType = "depth1_map"
) -> bool:
    """Skip a map or coadd permanently excluded by an operator."""
    key = processing_key(map_type, mapcat_id)
    client = mapcat_settings.client
    return bool(
        client.call(
            client.backend.maps.find,
            TimeDomainProcessing,
            processing_status="permafail",
            **key,
        )
    )


def check_if_processed(
    mapcat_id: UUID7,
    *,
    map_type: MapCatMapType = "depth1_map",
    completed_status: str = "completed",
    processing_status: str = "processing",
    stale_limit: TimeDelta = TimeDelta(2 * 3600, format="sec"),
) -> bool:
    key = processing_key(map_type, mapcat_id)
    client = mapcat_settings.client
    rows = client.call(client.backend.maps.find, TimeDomainProcessing, **key)
    return already_processed(
        rows[0] if rows else None,
        completed_status=completed_status,
        processing_status=processing_status,
        stale_limit=stale_limit,
    )


def already_processed(
    row: TimeDomainProcessing | None,
    *,
    stale_limit: TimeDelta,
    completed_status: str = "completed",
    processing_status: str = "processing",
) -> bool:
    if row is None:
        return False
    return bool(
        row.processing_status == completed_status
        or (
            row.processing_status == processing_status
            and row.processing_start is not None
            and Time.now() - Time(row.processing_start) < stale_limit
        )
    )


def sky_coverage_tiles(ra: float, dec: float) -> list[tuple[int, int]]:
    """
    Return the mapcat sky-coverage tiles (x, y) that can hold the point
    (ra, dec), in degrees, with ra in [0, 360).

    The mapcat tile indices are all positive: x is in [0, 36) and y is
    in [0, 18).
    """
    dec_idx = dec_to_index(dec)
    tiles = [(ra_to_index(ra), dec_idx)]
    return tiles


def set_processing_start(
    mapcat_id: UUID7, *, map_type: MapCatMapType = "depth1_map"
) -> None:
    client = mapcat_settings.client
    client.call(record_processing, client.backend.maps, mapcat_id, map_type)


async def start_processing(
    maps: ProvidesMapStorage, key: dict[str, UUID7], row: TimeDomainProcessing | None
) -> None:
    now = Time.now().to_datetime(timezone.utc)
    if row is None:
        await maps.create(
            TimeDomainProcessing(
                **key, processing_status="processing", processing_start=now
            ),
        )
    else:
        row.processing_status = "processing"
        row.processing_start = now
        row.processing_end = None
        await maps.update(row)


def load_pointing_model(map_id: UUID7) -> PointingModel | None:
    """Load the calibrated pointing model for a depth-one map."""
    client = mapcat_settings.client
    rows = client.call(client.backend.maps.find, PointingResidual, map_id=map_id)
    return rows[0].residual_model if rows else None


def save_pointing_model(
    map_id: UUID7,
    pointing_model: PointingModel,
    pointing_model_stats: PointingModelStats,
) -> None:
    """Save a calibrated pointing model and residual statistics."""
    if not isinstance(pointing_model, PointingModel):
        raise ValueError(
            f"Unsupported pointing model type {type(pointing_model)} for saving to DB."
        )
    client = mapcat_settings.client
    client.call(
        store_pointing_model,
        client.backend.maps,
        map_id,
        pointing_model,
        pointing_model_stats,
    )


async def store_pointing_model(
    storage: ProvidesMapStorage,
    map_id: UUID7,
    pointing_model: PointingModel,
    pointing_model_stats: PointingModelStats,
) -> None:
    rows = cast(
        list[PointingResidual], await storage.find(PointingResidual, map_id=map_id)
    )
    record = PointingResidual(
        map_id=map_id,
        pointing_residual_id=rows[0].pointing_residual_id if rows else None,
        residual_model=pointing_model,
        residual_stats=pointing_model_stats,
    )
    if rows:
        await storage.update(record)
    else:
        await storage.create(record)


def set_processing_end(
    mapcat_id: UUID7,
    *,
    map_type: MapCatMapType = "depth1_map",
    status: str = "completed",
) -> None:
    """Record the end time and final status for a map with a processing start."""
    client = mapcat_settings.client
    client.call(record_processing, client.backend.maps, mapcat_id, map_type, status)


async def record_processing(
    storage: ProvidesMapStorage,
    mapcat_id: UUID7,
    map_type: MapCatMapType,
    final_status: str | None = None,
) -> None:
    key = processing_key(map_type, mapcat_id)
    rows = cast(
        list[TimeDomainProcessing], await storage.find(TimeDomainProcessing, **key)
    )
    if final_status is None:
        await start_processing(storage, key, rows[0] if rows else None)
        return
    if not rows:
        raise ValueError(
            f"No processing_start status found for {map_type} {mapcat_id} when trying to set processing_end."
        )
    (row,) = rows
    row.processing_end = Time.now().to_datetime(timezone.utc)
    row.processing_status = final_status
    await storage.update(row)


def register_coadd(
    coadd: CoaddedRhoKappaMap,
    map_ids: list[UUID7],
    coadd_name: str,
    coadd_type: str,
    output_paths: dict[str, Path],
) -> UUID7:
    """
    Register a coadd in mapcat, and link it to its depth-1 maps.

    Parameters
    ----------
    coadd : CoaddedRhoKappaMap
        The coadd. It must have frequency, observation_start and
        observation_end.
    map_ids : list[UUID7]
        The map_id of each depth-1 map in the coadd.
    coadd_name : str
        A unique name for the coadd.
    coadd_type : str
        A tag for the type of coadd.
    output_paths : dict[str, Path]
        The FITS paths of the coadd, by field name. "flux" is necessary
        (it is the map_path). "rho", "kappa", "time_first", "time_mean" and
        "time_last" are optional. Paths are stored relative to
        MAPCAT_DEPTH_ONE_COADD_PARENT.

    Returns
    -------
    The coadd_id of the new row.
    """
    coadd_parent = mapcat_settings.depth_one_coadd_parent

    def _rel(key: str) -> str | None:
        path = output_paths.get(key)
        return str(Path(path).relative_to(coadd_parent)) if path else None

    row = DepthOneCoadd(
        coadd_name=coadd_name,
        coadd_type=coadd_type,
        map_path=_rel("flux"),
        ivar_path=_rel("kappa"),
        rho_path=_rel("rho"),
        kappa_path=_rel("kappa"),
        start_time_path=_rel("time_first"),
        mean_time_path=_rel("time_mean"),
        end_time_path=_rel("time_last"),
        frequency=coadd.frequency,
        ctime=(
            coadd.observation_start
            + (coadd.observation_end - coadd.observation_start) / 2
        ).to_datetime(timezone=timezone.utc),
        start_time=coadd.observation_start.to_datetime(timezone=timezone.utc),
        stop_time=coadd.observation_end.to_datetime(timezone=timezone.utc),
    )

    client = mapcat_settings.client
    client.call(store_coadd, client.backend.maps, row, map_ids)
    return row.coadd_id


async def store_coadd(
    storage: ProvidesMapStorage, row: DepthOneCoadd, map_ids: list[UUID7]
) -> None:
    inputs = list(dict.fromkeys(map_ids))
    if inputs:
        registered = await storage.select_maps(DepthOneMap, ids=inputs)
        if len(registered) != len(inputs):
            raise ValueError("All coadd inputs must be registered depth-one maps")
    await storage.create(row)
    for map_id in inputs:
        await storage.create(DepthOneToCoadd(map_id=map_id, coadd_id=row.coadd_id))
