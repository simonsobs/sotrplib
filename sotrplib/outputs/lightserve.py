"""
Output data directly to lightserve.
"""

import httpx
import uuid7
from astropy.time import TimezoneInfo
from lightcurvedb.models.cutout import Cutout
from lightcurvedb.models.flux import FluxMeasurement, MeasurementMetadata
from soauth.toolkit.client import SOAuth
from structlog import get_logger
from structlog.types import FilteringBoundLogger

from sotrplib.flags import FlagFilter, flag_mask
from sotrplib.sifter.core import SifterResult
from sotrplib.sims.sim_sources import SimulatedSource
from sotrplib.sources.sources import MeasuredSource

from .core import SourceOutput

UTC = TimezoneInfo(tzname="utc")


class LightServeOutput(SourceOutput):
    """
    Output source candidates to lightserve. Note that, for now, this only
    handles forced photometry output.
    """

    def __init__(
        self,
        hostname: str,
        token_tag: str | None = None,
        identity_server: str | None = None,
        flag_filter: FlagFilter | None = None,
        log: FilteringBoundLogger | None = None,
    ):
        self.hostname = hostname
        self.flag_filter = flag_filter or FlagFilter()
        self.token_tag = token_tag
        self.identity_server = identity_server
        self.log = log or get_logger()

    def client(self):
        if self.token_tag:
            soauth = SOAuth(
                token_tag=self.token_tag, identity_server=self.identity_server
            )
        else:
            soauth = None

        return httpx.Client(base_url=self.hostname, auth=soauth)

    def output(
        self,
        forced_photometry_candidates: list[MeasuredSource],
        sifter_result: SifterResult,
        map_name: str,
        mapcat_id: uuid7.UUID | None = None,
        pointing_sources: list[MeasuredSource] = [],  # for compatibility
        injected_sources: list[SimulatedSource] = [],  # for compatibility
    ):
        client = self.client()

        successful_uploads = 0
        total_uploads = 0

        source_translations = client.get("/sources/").json()
        socat_to_internal = {
            st["socat_id"]: st["source_id"]
            for st in source_translations
            if st.get("socat_id") is not None
        }
        # A native source UUID takes precedence over another row's external alias.
        socat_to_internal.update(
            (st["source_id"], st["source_id"]) for st in source_translations
        )

        for source in self.flag_filter.apply(
            forced_photometry_candidates + sifter_result.source_candidates
        ):
            if not source.crossmatches:
                self.log.warning(
                    "lightserve.output.skipping_source_no_crossmatch",
                    ra=source.ra.to_value("deg"),
                    dec=source.dec.to_value("deg"),
                )
                continue

            if source.observation_mean_time is None:
                self.log.warning(
                    "lightserve.output.skipping_source_no_observation_time",
                    ra=source.ra.to_value("deg"),
                    dec=source.dec.to_value("deg"),
                )
                continue

            catalog_id = source.crossmatches[0].catalog_idx
            source_id = socat_to_internal.get(str(catalog_id))
            if source_id is None:
                self.log.warning(
                    "lightserve.output.skipping_source_not_registered",
                    catalog_id=catalog_id,
                )
                continue
            fm = FluxMeasurement(
                measurement_id=uuid7.create(),
                frequency=90,
                module="i1",
                source_id=source_id,
                time=source.observation_mean_time.to_datetime(timezone=UTC),
                ra=source.ra.to_value("deg"),
                dec=source.dec.to_value("deg"),
                ra_uncertainty=(
                    source.err_ra.to_value("deg") if source.err_ra is not None else 0.0
                ),
                dec_uncertainty=(
                    source.err_dec.to_value("deg")
                    if source.err_dec is not None
                    else 0.0
                ),
                flux=source.flux.to_value("Jy") if source.flux is not None else 0.0,
                flux_err=(
                    source.err_flux.to_value("Jy")
                    if source.err_flux is not None
                    else 0.0
                ),
                extra=MeasurementMetadata(flags=[str(f) for f in source.flags]),
                flags=flag_mask(source.flags),
            ).model_dump_json()

            cut = (
                Cutout(
                    source_id=source_id,
                    data=source.thumbnail.tolist(),
                    time=source.observation_mean_time.to_datetime(timezone=UTC),
                    units=source.thumbnail_unit.to_string(),
                    frequency=90,
                    module="i1",
                    flags=flag_mask(source.flags),
                ).model_dump_json()
                if source.thumbnail is not None
                else "null"
            )

            response = client.put(
                "/observations/",
                content="{" + f'"flux_measurement":{fm},"cutout":{cut}' + "}",
                headers={"Content-Type": "application/json"},
            )

            if not response.is_success:
                self.log.error(
                    "lightserve.output.failed",
                    status_code=response.status_code,
                    response_text=response.text,
                )
            else:
                self.log.info(
                    "lightserve.output.success",
                    crossmatches=source.crossmatches,
                    ra=source.ra.to_value("deg"),
                    dec=source.dec.to_value("deg"),
                )
                successful_uploads += 1

            total_uploads += 1

        self.log.info(
            "lightserve.output.completed",
            successful_uploads=successful_uploads,
            total_uploads=total_uploads,
        )
