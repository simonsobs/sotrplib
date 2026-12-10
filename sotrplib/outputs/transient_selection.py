"""Automatically promote selected map-match groups to monitored sources."""

import asyncio
from datetime import UTC
from math import isfinite
from uuid import NAMESPACE_URL, UUID, uuid5

from astropy import units as u
from astropy.coordinates import SkyCoord
from lightcurvedb.models.exceptions import (
    CutoutNotFoundException,
    UnassignedSourceNotFoundException,
)
from lightcurvedb.models.review import CandidateDecisionCommand
from lightcurvedb.models.unassigned_flux import UnassignedFluxMeasurement
from lightcurvedb.models.unassigned_source import UnassignedSource

from sotrplib.outputs.core import MapMatchOutput
from sotrplib.outputs.lightcurvedb import LightcurveDBOutput, lightcurvedb_ra
from sotrplib.sifter.map_matching import MapMatchGroup, MapMatchSummary


class DirectTransientSelection(MapMatchOutput):
    def __init__(
        self,
        output: LightcurveDBOutput,
        min_significance: float | None,
        queue_historical_extraction: bool,
    ):
        self.lightcurvedb = output
        self.min_significance = min_significance
        self.queue_historical_extraction = queue_historical_extraction

    def output(self, summary: MapMatchSummary) -> None:
        groups = [
            group
            for group in summary.groups
            if group.confirmed
            and (
                self.min_significance is None
                or group.significance >= self.min_significance
            )
        ]
        if groups:
            asyncio.run(self.publish(groups))

    async def publish(self, groups: list[MapMatchGroup]) -> None:
        async with self.lightcurvedb.settings.backend as backend:
            for group in groups:
                await self.publish_group(backend, group)

    async def publish_group(self, backend, group: MapMatchGroup) -> None:
        position = SkyCoord(ra=group.ra, dec=group.dec)
        name = "SO-T J" + position.to_string("hmsdms", sep="", precision=1).replace(
            " ", ""
        )
        # Map matching assigns new group IDs on each run. Use the discovery
        # maps and sky position to find the same candidate on an identical replay.
        detections = {}
        for result, source in group.members:
            map_id = source.map_id or result.mapcat_id
            if (
                map_id is None
                or source.observation_mean_time is None
                or source.flux is None
                or not isfinite(source.flux.to_value(u.Jy))
            ):
                continue
            previous = detections.get(map_id)
            if previous is None or (source.snr or 0) > (previous.snr or 0):
                detections[map_id] = source
        if not detections:
            self.lightcurvedb.log.warning(
                "transient_selection.no_usable_measurements",
                group_id=str(group.group_id),
            )
            return

        key = ":".join(
            [self.lightcurvedb.mapcat_catalog, name, *sorted(map(str, detections))]
        )
        candidate_id = uuid5(NAMESPACE_URL, f"sotrplib:transient:{key}")
        measurements = {}
        for map_id, source in detections.items():
            converted = self.lightcurvedb.convert_measurement(
                source, candidate_id, mapcat_id=map_id
            )
            if converted is not None:
                measurements[str(map_id)] = converted
        if not measurements:
            return
        times = [flux.time for flux, _ in measurements.values()]

        # Serialize repeated submissions of this candidate across pipeline runs.
        # The provider operations use the backend's normal pooled connections.
        async with (
            backend.unassigned_sources.connect() as connection,
            connection.transaction(),
        ):
            await connection.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"sotrplib.transient:{candidate_id}",),
            )
            try:
                candidate = await backend.unassigned_sources.get(candidate_id)
            except UnassignedSourceNotFoundException:
                candidate = UnassignedSource(
                    source_id=candidate_id,
                    ra=lightcurvedb_ra(position.ra.deg),
                    dec=position.dec.deg,
                    first_seen=min(times),
                    last_seen=max(times),
                )
                await backend.unassigned_sources.create(candidate)

            if candidate.status not in ("unmatched", "novel"):
                return
            saved = {
                row.extra.map_id: row
                for row in await backend.unassigned_fluxes.get_for_source(candidate_id)
                if row.extra is not None
            }
            if candidate.status == "unmatched":
                await self.lightcurvedb.create_missing_instruments(
                    backend, [flux for flux, _ in measurements.values()]
                )
                for map_id, (flux, _) in measurements.items():
                    if map_id not in saved:
                        row = UnassignedFluxMeasurement.model_validate(
                            flux.model_dump(exclude={"assignment"})
                        )
                        await backend.unassigned_fluxes.create(row)
                        saved[map_id] = row
                decision = await backend.unassigned_sources.decide(
                    CandidateDecisionCommand(
                        source_id=candidate_id,
                        expected_version=candidate.version,
                        outcome="novel",
                        reviewer="sotrplib direct transient selection",
                        novel_name=name,
                        queue_historical_extraction=self.queue_historical_extraction,
                    )
                )
                source_id = decision.canonical_source_id
            else:
                # Unified storage promotes the candidate in place.
                metadata = candidate.review_metadata or {}
                source_id = UUID(
                    metadata.get("canonical_source_id", str(candidate.source_id))
                )

            for map_id, (_, cutout) in measurements.items():
                if cutout is None or map_id not in saved:
                    continue
                row = saved[map_id]
                try:
                    await backend.cutouts.retrieve_cutout(source_id, row.measurement_id)
                except CutoutNotFoundException:
                    flux = await backend.fluxes.get(row.measurement_id)
                    await backend.cutouts.create(
                        cutout.model_copy(
                            update={
                                **flux.model_dump(include={"assignment"}),
                                "source_id": source_id,
                                "measurement_id": row.measurement_id,
                                "time": row.time.astimezone(UTC),
                            }
                        )
                    )
            await backend.sources.update_fixed(source_id, {"monitored": True})
            self.lightcurvedb.log.info(
                "transient_selection.promoted",
                candidate_id=str(candidate_id),
                source_id=str(source_id),
            )
