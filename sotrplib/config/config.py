import logging
from pathlib import Path
from typing import Any, Literal

import structlog
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from sotrplib.config.source_catalog import (
    AllSourceCatalogConfigTypes,
)
from sotrplib.handlers.base import BaseRunner
from sotrplib.handlers.basic import PipelineRunner

from .blind_search import AllBlindSearchConfigTypes, EmptyBlindSearchConfig
from .forced_photometry import AllForcedPhotometryConfigTypes, EmptyPhotometryConfig
from .map_coadding import AllMapCoadderConfigTypes, EmptyMapCoadderConfig
from .map_matching import AllMapMatcherConfigTypes, EmptyMapMatcherConfig
from .maps import AllMapGeneratorConfigTypes
from .outputs import (
    MapMatchOutputConfigTypes,
    MapOutputConfigTypes,
    SourceOutputConfigTypes,
    TransientSelectionConfig,
)
from .pointing_residual import (
    AllPointingResidualConfigTypes,
    EmptyPointingResidualConfig,
)
from .postprocessors import AllPostprocessorConfigTypes
from .preprocessors import AllPreprocessorConfigTypes
from .sifter import AllSifterConfigTypes, EmptySifterConfig
from .source_injector import AllSourceInjectorConfigTypes, EmptySourceInjectorConfig
from .source_simulation import AllSourceSimulationConfigTypes
from .source_subtractor import (
    AllSourceSubtractorConfigTypes,
    EmptySourceSubtractorConfig,
)


class Settings(BaseSettings):
    # Telescope choice
    observatory: Literal["SO", "ACT", "SPT"] = "SO"
    instrument: Literal["LAT", "ACTPol", "SPT3G", "SAT1", "SAT2", "SAT3"] = "LAT"

    maps: AllMapGeneratorConfigTypes = []
    "Input maps"

    map_coadder: AllMapCoadderConfigTypes = Field(default_factory=EmptyMapCoadderConfig)
    "Map coadders"

    source_simulators: list[AllSourceSimulationConfigTypes] = []
    "Any source simulators to add sources to the map"

    source_injector: AllSourceInjectorConfigTypes = Field(
        default_factory=EmptySourceInjectorConfig
    )
    "Source injector to use for adding simulated sources to maps"

    source_catalogs: list[AllSourceCatalogConfigTypes] = []
    "Source catalogs to use"

    preprocessors: list[AllPreprocessorConfigTypes] = []
    "Map pre-processors"

    postprocessors: list[AllPostprocessorConfigTypes] = []
    "Map post-processors"

    pointing_provider: AllForcedPhotometryConfigTypes = Field(
        default_factory=EmptyPhotometryConfig
    )
    "Pointing provider settings"

    pointing_residual: AllPointingResidualConfigTypes = Field(
        default_factory=EmptyPointingResidualConfig
    )
    "Pointing residual settings"

    forced_photometry: AllForcedPhotometryConfigTypes = Field(
        default_factory=EmptyPhotometryConfig
    )
    "Forced photometry settings"

    source_subtractor: AllSourceSubtractorConfigTypes = Field(
        default_factory=EmptySourceSubtractorConfig
    )
    "Source subtraction settings"

    blind_search: AllBlindSearchConfigTypes = Field(
        default_factory=EmptyBlindSearchConfig
    )
    "Blind search settings"

    sifter: AllSifterConfigTypes = Field(default_factory=EmptySifterConfig)
    "Sifting settings"

    map_matcher: AllMapMatcherConfigTypes = Field(default_factory=EmptyMapMatcherConfig)
    "Grouping of transient candidates across maps of the same observation"

    transient_selection: TransientSelectionConfig | None = None
    "Optional direct promotion of confirmed map-match groups."

    source_outputs: list[SourceOutputConfigTypes] = []
    "Source output settings"

    map_outputs: list[MapOutputConfigTypes] = []
    "Map output settings"

    map_match_outputs: list[MapMatchOutputConfigTypes] = []
    "Map-match output settings: what to write with the groups of each run"

    runner: Literal["basic", "prefect"] = "basic"
    "Runner to use for the pipeline: 'basic' or 'prefect'"

    profile: bool = False
    "Enable pyinstrument profiling"

    log_level: int | str = logging.INFO

    seed: int | None = None
    "Seed for the random and numpy.random generators. If None, do not set a seed."

    # Read environment and command line settings to override default
    model_config = SettingsConfigDict(env_prefix="sotrp_", extra="ignore")

    # Read json config settings to override default + environment
    @classmethod
    def from_file(cls, config_path: Path | str) -> "Settings":
        with open(config_path, "r") as handle:
            return cls.model_validate_json(handle.read())

    def to_dependencies(self) -> dict[str, Any]:
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(self.log_level),
        )
        log = structlog.get_logger()

        contents = {
            "map_coadder": self.map_coadder.to_coadder(log=log),
            "source_simulators": [
                x.to_simulator(log=log) for x in self.source_simulators
            ],
            "source_injector": self.source_injector.to_injector(log=log),
            "source_catalogs": [
                x.to_source_catalog(log=log) for x in self.source_catalogs
            ],
            "preprocessors": [x.to_preprocessor(log=log) for x in self.preprocessors],
            "pointing_provider": self.pointing_provider.to_forced_photometry(log=log),
            "pointing_residual_model": self.pointing_residual.to_residuals(log=log),
            "postprocessors": [
                x.to_postprocessor(log=log) for x in self.postprocessors
            ],
            "forced_photometry": self.forced_photometry.to_forced_photometry(log=log),
            "source_subtractor": self.source_subtractor.to_source_subtractor(log=log),
            "blind_search": self.blind_search.to_search_provider(log=log),
            "sifter": self.sifter.to_sifter(log=log),
            "map_matcher": self.map_matcher.to_matcher(log=log),
            "source_outputs": [x.to_output(log=log) for x in self.source_outputs],
            "map_outputs": [x.to_output(log=log) for x in self.map_outputs],
            "map_match_outputs": [x.to_output(log=log) for x in self.map_match_outputs],
        }
        if self.transient_selection is not None:
            contents["map_match_outputs"].append(
                self.transient_selection.to_output(log=log)
            )
        return contents

    def to_runner(self) -> BaseRunner:
        match self.runner:
            case "basic":
                return self.to_basic()
            case "prefect":
                return self.to_prefect()

    def to_basic(self) -> BaseRunner:
        return PipelineRunner(**self.to_dependencies(), profile=self.profile)

    def to_prefect(self) -> BaseRunner:
        # Import here to avoid hard dependency on Prefect for non-Prefect runners
        from ..handlers.prefect import PrefectRunner

        return PrefectRunner(**self.to_dependencies(), profile=self.profile)
