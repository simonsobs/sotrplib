"""
Map Coadding configuration
"""

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field
from structlog.types import FilteringBoundLogger

from sotrplib.flags import FlagFilter
from sotrplib.maps.map_coadding import (
    EmptyMapCoadder,
    IntensityMapCoadder,
    MapCoadder,
    RhoKappaMapCoadder,
)


class MapCoadderConfig(BaseModel, ABC):
    coadd_type: str

    input_flag_filter: FlagFilter = Field(default_factory=FlagFilter)
    "An input map that this filter excludes is not coadded."

    @abstractmethod
    def to_coadder(
        self,
        log: FilteringBoundLogger | None = None,
    ) -> MapCoadder:
        return


class EmptyMapCoadderConfig(MapCoadderConfig):
    coadd_type: Literal["empty"] = "empty"

    def to_coadder(self, log: FilteringBoundLogger | None = None) -> MapCoadder:
        return EmptyMapCoadder()


class RhoKappaMapCoadderConfig(MapCoadderConfig):
    coadd_type: Literal["rhokappa"] = "rhokappa"

    frequencies: list[str] | None = None
    arrays: list[str] | None = None
    instrument: str | None = None

    def to_coadder(
        self,
        log: FilteringBoundLogger | None = None,
    ) -> MapCoadder:
        return RhoKappaMapCoadder(
            frequencies=self.frequencies,
            arrays=self.arrays,
            instrument=self.instrument,
            input_flag_filter=self.input_flag_filter,
            log=log,
        )


class IntensityMapCoadderConfig(MapCoadderConfig):
    coadd_type: Literal["intensity"] = "intensity"

    frequencies: list[str] | None = None
    arrays: list[str] | None = None
    instrument: str | None = None

    def to_coadder(
        self,
        log: FilteringBoundLogger | None = None,
    ) -> MapCoadder:
        return IntensityMapCoadder(
            frequencies=self.frequencies,
            arrays=self.arrays,
            instrument=self.instrument,
            input_flag_filter=self.input_flag_filter,
            log=log,
        )


AllMapCoadderConfigTypes = (
    RhoKappaMapCoadderConfig | IntensityMapCoadderConfig | EmptyMapCoadderConfig
)
