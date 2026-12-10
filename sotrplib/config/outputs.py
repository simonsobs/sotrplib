from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from lightcurvedb.config import Settings as LightcurveDBSettings
from pydantic import BaseModel, Field
from structlog.types import FilteringBoundLogger

from sotrplib.flags import FlagFilter
from sotrplib.outputs.core import (
    CutoutImageOutput,
    JSONMapMatchOutput,
    JSONSerializer,
    MapOutputSerializer,
    PickleSerializer,
    SourceOutput,
)
from sotrplib.outputs.lightcurvedb import LightcurveDBOutput
from sotrplib.outputs.lightserve import LightServeOutput
from sotrplib.outputs.parquet import ParquetOutput
from sotrplib.outputs.transient_selection import DirectTransientSelection


class OutputConfig(BaseModel, ABC):
    output_type: str

    @abstractmethod
    def to_output(self, log: FilteringBoundLogger | None = None) -> SourceOutput:
        return


class PickleOutputConfig(OutputConfig):
    output_type: Literal["pickle"] = "pickle"
    directory: Path

    def to_output(self, log: FilteringBoundLogger | None = None) -> PickleSerializer:
        return PickleSerializer(directory=self.directory)


class JSONOutputConfig(OutputConfig):
    output_type: Literal["json"] = "json"
    directory: Path

    def to_output(self, log: FilteringBoundLogger | None = None) -> JSONSerializer:
        return JSONSerializer(directory=self.directory)


class MapOutputConfig(OutputConfig):
    output_type: Literal["maps"] = "maps"
    directory: Path
    fields: list[str]
    stage: Literal["filtered", "processed"] = "processed"
    "Save filtered rho/kappa before finalization, or final products after processing."

    def to_output(self, log: FilteringBoundLogger | None = None) -> MapOutputSerializer:
        return MapOutputSerializer(
            directory=self.directory, field_ids=self.fields, log=log, stage=self.stage
        )


class CutoutImageOutputConfig(OutputConfig):
    output_type: Literal["cutout"] = "cutout"
    directory: Path

    def to_output(self, log: FilteringBoundLogger | None = None) -> CutoutImageOutput:
        return CutoutImageOutput(directory=self.directory)


class LightServeOutputConfig(OutputConfig):
    output_type: Literal["lightserve"] = "lightserve"
    hostname: str
    token_tag: str | None = None
    identity_server: str | None = None
    flag_filter: FlagFilter = Field(default_factory=FlagFilter)
    "Measurements to exclude by flag. The default excludes nothing."

    def to_output(self, log: FilteringBoundLogger | None = None) -> SourceOutput:
        return LightServeOutput(
            hostname=self.hostname,
            token_tag=self.token_tag,
            identity_server=self.identity_server,
            flag_filter=self.flag_filter,
            log=log,
        )


class LightcurveDBOutputConfig(OutputConfig):
    output_type: Literal["lightcurvedb"] = "lightcurvedb"
    override_settings: dict | None = None
    "Over-ride individual settings from the LightcurveDB environment variable setup."
    upsert_sources: bool = False
    "Register an unknown crossmatched target when writing an observation. Existing sources keep their catalog metadata."
    create_instruments: bool = True
    "Create the LightcurveDB instrument (band, tube) of a measurement if it is not registered."
    telescope: str = "lat"
    "The telescope of the instruments that the output creates."
    instrument: str = "latr"
    "The instrument name of the instruments that the output creates."
    mapcat_catalog: str = "default"
    "Stable name of the MapCat archive. Use the same value in live and historical processing."
    photometry_product: str = "forced"
    "Name of the photometry product used to identify retries of a measurement."
    flag_filter: FlagFilter = Field(default_factory=FlagFilter)
    "Measurements to exclude by flag. The default excludes nothing."

    def to_output(self, log: FilteringBoundLogger | None = None) -> SourceOutput:
        settings = LightcurveDBSettings(**(self.override_settings or {}))
        return LightcurveDBOutput(
            settings=settings,
            upsert_sources=self.upsert_sources,
            create_instruments=self.create_instruments,
            telescope=self.telescope,
            instrument=self.instrument,
            mapcat_catalog=self.mapcat_catalog,
            photometry_product=self.photometry_product,
            flag_filter=self.flag_filter,
            log=log,
        )


class ParquetOutputConfig(OutputConfig):
    output_type: Literal["parquet"] = "parquet"
    directory: Path
    output_source_candidates: bool = True
    output_transient_candidates: bool = True
    output_noise_candidates: bool = False
    flag_filter: FlagFilter = Field(default_factory=FlagFilter)
    "Measurements to exclude by flag. The default excludes nothing."

    def to_output(self, log: FilteringBoundLogger | None = None) -> ParquetOutput:
        return ParquetOutput(
            directory=self.directory,
            output_source_candidates=self.output_source_candidates,
            output_transient_candidates=self.output_transient_candidates,
            output_noise_candidates=self.output_noise_candidates,
            flag_filter=self.flag_filter,
            log=log,
        )


class JSONMapMatchOutputConfig(OutputConfig):
    output_type: Literal["json"] = "json"
    directory: Path
    include_all_groups: bool = False
    "If False, list only the notable groups. The file counts the other groups."

    def to_output(self, log: FilteringBoundLogger | None = None) -> JSONMapMatchOutput:
        return JSONMapMatchOutput(
            directory=self.directory,
            include_all_groups=self.include_all_groups,
            log=log,
        )


class TransientSelectionConfig(BaseModel):
    """Opt-in promotion of confirmed map-match groups in LightcurveDB."""

    mode: Literal["direct"] = "direct"
    min_significance: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    queue_historical_extraction: bool = True
    mapcat_catalog: str = Field(default="default", min_length=1)
    override_settings: dict | None = None

    def to_output(
        self, log: FilteringBoundLogger | None = None
    ) -> DirectTransientSelection:
        settings = LightcurveDBSettings(**(self.override_settings or {}))
        if settings.backend_type not in ("postgres", "timescale"):
            raise ValueError(
                "Direct transient selection requires PostgreSQL or TimescaleDB"
            )
        return DirectTransientSelection(
            LightcurveDBOutput(
                settings,
                mapcat_catalog=self.mapcat_catalog,
                photometry_product="blind",
                log=log,
            ),
            self.min_significance,
            self.queue_historical_extraction,
        )


AllOutputConfigTypes = (
    PickleOutputConfig
    | JSONOutputConfig
    | MapOutputConfig
    | CutoutImageOutputConfig
    | LightServeOutputConfig
    | LightcurveDBOutputConfig
    | ParquetOutputConfig
)

SourceOutputConfigTypes = (
    PickleOutputConfig
    | JSONOutputConfig
    | LightcurveDBOutputConfig
    | LightServeOutputConfig
    | CutoutImageOutputConfig
    | ParquetOutputConfig
)

MapOutputConfigTypes = MapOutputConfig

MapMatchOutputConfigTypes = JSONMapMatchOutputConfig
