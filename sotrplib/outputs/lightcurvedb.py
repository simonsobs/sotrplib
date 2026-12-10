"""
Output data directly to lightserve.
"""

import asyncio
from datetime import timezone
from uuid import UUID

import uuid7
from astropy.time import Time, TimezoneInfo
from lightcurvedb.config import Settings as LightcurveDBSettings
from lightcurvedb.models.cutout import Cutout
from lightcurvedb.models.exceptions import (
    InstrumentNotFoundException,
    SourceNotFoundException,
)
from lightcurvedb.models.flux import FluxMeasurement, MeasurementMetadata
from lightcurvedb.models.instrument import Instrument
from lightcurvedb.models.source import Source
from structlog import get_logger
from structlog.types import FilteringBoundLogger

from sotrplib.flags import FlagFilter, flag_mask
from sotrplib.sifter.core import SifterResult
from sotrplib.sims.sim_sources import SimulatedSource
from sotrplib.sources.sources import MeasuredSource

from .core import SourceOutput

UTC = TimezoneInfo(tzname="utc")


def lightcurvedb_ra(ra_deg: float) -> float:
    """
    Return the RA in the lightcurvedb range [-180, 180) degrees. The
    lightcurvedb tables reject an RA that is not in this range, and sotrplib
    gives RA in [0, 360).
    """
    return (ra_deg + 180.0) % 360.0 - 180.0


class LightcurveDBOutput(SourceOutput):
    """
    Output source candidates to straight to lightcurveDB. Note that, for now,
    this only handles forced photometry output. This should be used for
    development or when you have direct access to the database server.
    """

    def __init__(
        self,
        settings: LightcurveDBSettings,
        upsert_sources: bool = False,
        create_instruments: bool = True,
        telescope: str = "lat",
        instrument: str = "latr",
        flag_filter: FlagFilter | None = None,
        log: FilteringBoundLogger | None = None,
        *,
        mapcat_catalog: str = "default",
        photometry_product: str = "forced",
    ):
        self.settings = settings
        self.flag_filter = flag_filter or FlagFilter()
        self.upsert_sources = upsert_sources
        self.create_instruments = create_instruments
        self.telescope = telescope
        self.instrument = instrument
        self.mapcat_catalog = mapcat_catalog
        self.photometry_product = photometry_product
        self.log = log or get_logger()

    async def _lookup_or_create_source_id(
        self,
        backend,
        socat_id: UUID,
        name: str,
        ra: float,
        dec: float,
    ) -> UUID | None:
        """
        Resolve the catalog UUID or its external alias. New sources retain
        their catalog UUID when copied into another LightcurveDB deployment.
        """
        try:
            existing = await backend.sources.get_by_socat_id(socat_id)
            return existing.source_id
        except SourceNotFoundException:
            if not self.upsert_sources:
                return None

            source_id = await backend.sources.create(
                source=Source(
                    source_id=socat_id,
                    name=name,
                    ra=lightcurvedb_ra(ra),
                    dec=dec,
                    variable=False,
                    extra=None,
                )
            )

            await self.log.ainfo(
                "lightcurvedb.output.upserted_source",
                socat_id=socat_id,
                source_id=str(source_id),
            )
            return source_id

    async def _extract_and_upsert_sources(
        self, forced_photometry_candidates: list[MeasuredSource]
    ) -> dict[UUID, UUID]:
        source_translations: dict[UUID, UUID] = {}

        async with self.settings.backend as backend:
            for source in forced_photometry_candidates:
                if not source.crossmatches:
                    self.log.warning(
                        "lightcurvedb.output.skipping_source_no_crossmatch",
                        ra=source.ra.to_value("deg"),
                        dec=source.dec.to_value("deg"),
                    )
                    continue

                socat_id = source.crossmatches[0].catalog_idx

                if socat_id is None or socat_id in source_translations:
                    continue

                source_id = await self._lookup_or_create_source_id(
                    backend,
                    socat_id,
                    str(source.crossmatches[0].source_id),
                    source.ra.to_value("deg"),
                    source.dec.to_value("deg"),
                )

                if source_id is not None:
                    source_translations[socat_id] = source_id

        return source_translations

    def _convert_internal_to_lightcurvedb_source(
        self,
        input_measurement: MeasuredSource,
        socat_to_internal: dict[UUID, UUID],
        map_time: Time | None = None,
        map_name: str | None = None,
        mapcat_id: uuid7.UUID | None = None,
    ) -> tuple[FluxMeasurement, Cutout | None] | None:
        if not input_measurement.crossmatches:
            self.log.warning(
                "lightcurvedb.output.skipping_source_no_crossmatch",
                ra=input_measurement.ra.to_value("deg"),
                dec=input_measurement.dec.to_value("deg"),
            )
            return None

        source_id = socat_to_internal.get(input_measurement.crossmatches[0].catalog_idx)

        if source_id is None:
            self.log.warning(
                "lightcurvedb.output.skipping_source_not_registered",
                socat_id=input_measurement.crossmatches[0].catalog_idx,
                ra=input_measurement.ra.to_value("deg"),
                dec=input_measurement.dec.to_value("deg"),
            )
            return None

        return self.convert_measurement(
            input_measurement, source_id, map_time=map_time, mapcat_id=mapcat_id
        )

    def convert_measurement(
        self,
        input_measurement: MeasuredSource,
        source_id: UUID,
        *,
        map_time: Time | None = None,
        mapcat_id: UUID | None = None,
    ) -> tuple[FluxMeasurement, Cutout | None] | None:
        """Convert a measurement for a known canonical LightcurveDB source."""
        if input_measurement.frequency is None or input_measurement.array is None:
            self.log.warning(
                "lightcurvedb.output.skipping_source_no_frequency_or_array",
                frequency=input_measurement.frequency,
                array=input_measurement.array,
                ra=input_measurement.ra.to_value("deg"),
                dec=input_measurement.dec.to_value("deg"),
            )
            return None

        frequency = int(input_measurement.frequency.to_value("GHz"))
        module = input_measurement.array
        metadata = {"flags": [str(f) for f in input_measurement.flags]}
        map_id = input_measurement.map_id or mapcat_id
        if map_id is not None:
            metadata["map_id"] = str(map_id)
            map_type = input_measurement.map_type
            if map_type is not None:
                metadata.update(
                    map_type=map_type,
                    mapcat_catalog=self.mapcat_catalog,
                    photometry_product=self.photometry_product,
                )
                if input_measurement.fit_failed or input_measurement.flux is None:
                    metadata["photometry_failure"] = (
                        "Forced photometry returned no usable flux"
                    )

        fm = FluxMeasurement(
            measurement_id=input_measurement.measurement_id,
            frequency=frequency,
            module=module,
            source_id=source_id,
            time=(
                input_measurement.observation_mean_time.to_datetime(timezone=UTC)
                if input_measurement.observation_mean_time is not None
                else (
                    map_time.to_datetime(timezone=timezone.utc)
                    if map_time is not None
                    else None
                )
            ),
            ra=lightcurvedb_ra(input_measurement.ra.to_value("deg")),
            dec=input_measurement.dec.to_value("deg"),
            ra_uncertainty=(
                input_measurement.err_ra.to_value("deg")
                if input_measurement.err_ra is not None
                else 0.0
            ),
            dec_uncertainty=(
                input_measurement.err_dec.to_value("deg")
                if input_measurement.err_dec is not None
                else 0.0
            ),
            flux=(
                input_measurement.flux.to_value("Jy")
                if input_measurement.flux is not None
                else 0.0
            ),
            flux_err=(
                input_measurement.err_flux.to_value("Jy")
                if input_measurement.err_flux is not None
                else 0.0
            ),
            extra=MeasurementMetadata(**metadata),
            flags=flag_mask(input_measurement.flags),
        )

        cutout = (
            Cutout(
                data=input_measurement.thumbnail.tolist(),
                time=(
                    input_measurement.observation_mean_time.to_datetime(timezone=UTC)
                    if input_measurement.observation_mean_time is not None
                    else (
                        map_time.to_datetime(timezone=timezone.utc)
                        if map_time is not None
                        else None
                    )
                ),
                units=(
                    input_measurement.thumbnail_unit.to_string()
                    if input_measurement.thumbnail_unit is not None
                    else (
                        input_measurement.flux.unit.to_string()
                        if input_measurement.flux is not None
                        else "Jy"
                    )
                ),
                frequency=frequency,
                module=module,
                source_id=source_id,
                flags=fm.flags,
            )
            if input_measurement.thumbnail is not None
            else None
        )

        return fm, cutout

    def _convert_all_sources(
        self,
        sources: list[MeasuredSource],
        socat_to_internal: dict[UUID, UUID],
        map_time: Time | None = None,
        map_name: str | None = None,
        mapcat_id: uuid7.UUID | None = None,
    ) -> tuple[list[FluxMeasurement], list[Cutout | None]]:
        flux_measurements = []
        cutouts = []

        for source in sources:
            result = self._convert_internal_to_lightcurvedb_source(
                source,
                socat_to_internal,
                map_time,
                map_name=map_name,
                mapcat_id=mapcat_id,
            )
            if result is not None:
                fm, cutout = result
                flux_measurements.append(fm)
                cutouts.append(cutout)

        return flux_measurements, cutouts

    async def create_missing_instruments(
        self, backend, flux_measurements: list[FluxMeasurement]
    ) -> None:
        """
        Create the lightcurvedb instruments (frequency, module) of the
        measurements that are not in the instruments table. Each flux row
        must refer to a registered instrument.
        """
        for frequency, module in sorted(
            {(fm.frequency, fm.module) for fm in flux_measurements}
        ):
            try:
                await backend.instruments.get(frequency=frequency, module=module)
            except InstrumentNotFoundException:
                await backend.instruments.create_batch(
                    [
                        Instrument(
                            frequency=frequency,
                            module=module,
                            telescope=self.telescope,
                            instrument=self.instrument,
                            details={"created_by": "sotrplib"},
                        )
                    ]
                )
                await self.log.ainfo(
                    "lightcurvedb.output.created_instrument",
                    frequency=frequency,
                    module=module,
                )

    async def _upload_sources(
        self,
        flux_measurements: list[FluxMeasurement],
        cutouts: list[Cutout | None],
    ) -> int:
        async with self.settings.backend as backend:
            if self.create_instruments:
                await self.create_missing_instruments(backend, flux_measurements)
            create_for_map = getattr(backend.fluxes, "create_for_map", None)
            legacy_fluxes = []
            legacy_cutouts = []
            successful = 0
            for fm, cutout in zip(flux_measurements, cutouts, strict=True):
                key = getattr(fm, "map_photometry_key", None)
                if create_for_map is not None and key is not None:
                    failure = getattr(fm.extra, "photometry_failure", None)
                    if failure is not None:
                        self.log.warning(
                            "lightcurvedb.output.skipping_failed_map_photometry",
                            source_id=str(fm.source_id),
                            **key.model_dump(mode="json"),
                            reason=failure,
                        )
                    else:
                        await create_for_map(fm, cutout=cutout)
                        successful += 1
                else:
                    legacy_fluxes.append(fm)
                    if cutout is not None:
                        legacy_cutouts.append(
                            cutout.model_copy(
                                update={"measurement_id": fm.measurement_id}
                            )
                        )
            if legacy_fluxes:
                await backend.fluxes.create_batch(legacy_fluxes)
            if legacy_cutouts:
                await backend.cutouts.create_batch(legacy_cutouts)

        return successful + len(legacy_fluxes)

    async def _flux_upload_flow(
        self,
        forced_photometry_candidates: list[MeasuredSource],
        map_time: Time | None = None,
        map_name: str | None = None,
        mapcat_id: uuid7.UUID | None = None,
    ):
        socat_to_internal = await self._extract_and_upsert_sources(
            forced_photometry_candidates=forced_photometry_candidates
        )
        flux_measurements, cutouts = self._convert_all_sources(
            sources=forced_photometry_candidates,
            socat_to_internal=socat_to_internal,
            map_time=map_time,
            map_name=map_name,
            mapcat_id=mapcat_id,
        )
        return await self._upload_sources(
            flux_measurements=flux_measurements, cutouts=cutouts
        )

    def output(
        self,
        forced_photometry_candidates: list[MeasuredSource],
        sifter_result: SifterResult,
        map_name: str,
        mapcat_id: uuid7.UUID | None = None,
        pointing_sources: list[MeasuredSource] = [],  # for compatibility
        injected_sources: list[SimulatedSource] = [],  # for compatibility
    ):
        n_input = len(forced_photometry_candidates)
        forced_photometry_candidates = self.flag_filter.apply(
            forced_photometry_candidates
        )
        total_uploads = len(forced_photometry_candidates)

        successful_uploads = asyncio.run(
            self._flux_upload_flow(
                forced_photometry_candidates,
                map_name=map_name,
                mapcat_id=mapcat_id,
            )
        )

        self.log.info(
            "lightcurvedb.output.completed",
            successful_uploads=successful_uploads,
            total_uploads=total_uploads,
            excluded_by_flags=n_input - total_uploads,
        )
