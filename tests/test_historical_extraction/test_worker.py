import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from lightcurvedb.config import Settings
from lightcurvedb.models.flux import FluxMeasurement, MeasurementMetadata
from lightcurvedb.models.historical_extraction import HistoricalExtractionRun
from lightcurvedb.models.mapcat import DepthOneMap, SkyCoverage
from lightcurvedb.models.source import Source
from lightcurvedb.toolkit.maps.settings import settings as mapcat_settings
from pixell import enmap

from sotrplib.historical_extraction import ExtractionConfig, claim_run, extract_run
from sotrplib.outputs.lightcurvedb import LightcurveDBOutput


@pytest.mark.parametrize("ra", [15.0, -0.03])
def test_historical_worker_reads_small_boxes_and_writes_canonical_source(
    tmp_path, monkeypatch, ra
):
    monkeypatch.setattr(mapcat_settings, "depth_one_parent", tmp_path)
    # A point source near the cutout center in a map much larger than the read box.
    pos = SkyCoord(ra * u.deg, 2.0 * u.deg)
    center = np.array([pos.dec.rad, pos.ra.rad])
    shape, wcs = enmap.geometry(
        pos=center, shape=(240, 240), res=0.5 * u.arcmin.to(u.rad)
    )
    y, x = enmap.posmap(shape, wcs) - center[:, None, None]
    x = (x + np.pi) % (2 * np.pi) - np.pi
    flux = 0.08 * np.exp(-(x**2 + y**2) / (2 * (2.2 * u.arcmin.to(u.rad) / 2.355) ** 2))
    weight = np.full(shape, 1e6)
    enmap.write_map(str(tmp_path / "rho.fits"), enmap.ndmap(flux * weight, wcs))
    enmap.write_map(str(tmp_path / "kappa.fits"), enmap.ndmap(weight, wcs))
    enmap.write_map(str(tmp_path / "no_coverage.fits"), enmap.zeros(shape, wcs))
    enmap.write_map(str(tmp_path / "time.fits"), enmap.full(shape, wcs, 60.0))

    reads = []
    read_map = enmap.read_map

    def read_box(path, **kwargs):
        result = read_map(path, **kwargs)
        reads.append((Path(path).name, kwargs["box"], result.shape))
        return result

    monkeypatch.setattr(enmap, "read_map", read_box)
    cutoff = datetime(2025, 1, 4, tzinfo=UTC)
    start = cutoff - timedelta(days=2)
    source = Source(ra=ra, dec=2.0)
    run = HistoricalExtractionRun(
        extraction_id=uuid4(),
        source_id=source.source_id,
        status="queued",
        created_at=cutoff,
        updated_at=cutoff,
        last_error=None,
    )
    measured = DepthOneMap(
        map_name="measured",
        rho_path="rho.fits",
        kappa_path="kappa.fits",
        mean_time_path="time.fits",
        tube_slot="pa5",
        frequency="f090",
        ctime=start,
        start_time=start,
        stop_time=start + timedelta(minutes=4),
    )

    def another(**fields):
        map_id = uuid4()
        return measured.model_copy(
            update={"map_id": map_id, "map_name": str(map_id), **fields}
        )

    detected_map = another(tube_slot="pa6", rho_path="must_not_be_read.fits")
    detection = FluxMeasurement(
        measurement_id=uuid4(),
        source_id=source.source_id,
        frequency=90,
        module=detected_map.tube_slot,
        time=start + timedelta(seconds=60),
        ra=ra,
        dec=2.0,
        ra_uncertainty=None,
        dec_uncertainty=None,
        flux=0.08,
        flux_err=0.001,
        extra=MeasurementMetadata(map_id=str(detected_map.map_id)),
    )
    no_coverage = another(kappa_path="no_coverage.fits")
    missing = another(kappa_path="missing.fits", mean_time_path=None)
    unfiltered = another(rho_path=None)
    wrong_tile = another()
    future = another(
        ctime=cutoff, start_time=cutoff, stop_time=cutoff + timedelta(hours=1)
    )

    async def check():
        settings = Settings(
            backend_type="sqlite", sqlite_path=tmp_path / "catalog.sqlite"
        )
        async with settings.backend as storage:
            await storage.sources.create(source)
            for row in [
                detected_map,
                measured,
                no_coverage,
                missing,
                unfiltered,
                wrong_tile,
                future,
            ]:
                await storage.maps.create(row)
                x = 3 if row is wrong_tile else (int((ra % 360) // 10))
                await storage.maps.create(SkyCoverage(map_id=row.map_id, x=x, y=9))

            current = run

            async def update_status(snapshot, status, *, last_error=None):
                nonlocal current
                if snapshot != current:
                    return None
                current = current.model_copy(
                    update={
                        "status": status,
                        "updated_at": current.updated_at + timedelta(microseconds=1),
                        "last_error": last_error,
                    }
                )
                return current

            saved = {}

            async def create_for_map(flux, *, cutout):
                key = flux.map_photometry_key.map_id
                return saved.setdefault(key, (flux, cutout))[0].measurement_id

            backend = SimpleNamespace(
                sources=storage.sources,
                maps=storage.maps,
                fluxes=SimpleNamespace(
                    create_for_map=AsyncMock(side_effect=create_for_map),
                    get_all_for_source=AsyncMock(
                        side_effect=lambda _: [
                            detection,
                            *(flux for flux, _ in saved.values()),
                        ]
                    ),
                ),
                historical_extractions=SimpleNamespace(
                    get_run=AsyncMock(side_effect=lambda _: current),
                    update_status=AsyncMock(side_effect=update_status),
                ),
            )
            output = LightcurveDBOutput(settings, create_instruments=False)
            config = ExtractionConfig()
            claimed = await claim_run(backend, run.extraction_id)
            assert await claim_run(backend, run.extraction_id) is None
            assert (
                await extract_run(backend, output, claimed, tmp_path, config)
                == "failed"
            )
            assert current.last_error.startswith("1 map(s)")

            directory = tmp_path / str(run.extraction_id)
            manifest = json.loads((directory / "manifest.json").read_text())
            assert set(manifest["map_ids"]) == {
                str(row.map_id)
                for row in (detected_map, measured, no_coverage, missing)
            }
            assert manifest["maps_without_filtered_products"] == 1
            (report,) = directory.glob("outcomes-*.jsonl")
            outcomes = {
                row["map_id"]: row["outcome"]
                for row in map(json.loads, report.read_text().splitlines())
            }
            assert outcomes == {
                str(detected_map.map_id): "already_measured",
                str(measured.map_id): "measured",
                str(no_coverage.map_id): "no_coverage",
                str(missing.map_id): "error",
            }

            detection_outcome = next(
                row
                for row in map(json.loads, report.read_text().splitlines())
                if row["map_id"] == str(detected_map.map_id)
            )
            assert detection_outcome["measurement_id"] == str(detection.measurement_id)

            flux, cutout = saved[measured.map_id]
            assert flux.source_id == cutout.source_id == source.source_id
            assert flux.time == start + timedelta(seconds=60)
            assert flux.flux == pytest.approx(0.08, rel=0.1)
            assert flux.map_photometry_key.map_type == "depth1_map"
            assert cutout.units == "Jy"
            assert min(np.shape(cutout.data)) > 1
            assert all(
                box is not None and max(read_shape) < max(shape)
                for _, box, read_shape in reads
            )
            assert backend.fluxes.create_for_map.await_count == 1

            # A retry reuses the manifest and skips maps already written.
            enmap.write_map(str(tmp_path / "missing.fits"), enmap.ndmap(weight, wcs))
            added = another()
            await storage.maps.create(added)
            await storage.maps.create(
                SkyCoverage(map_id=added.map_id, x=int((ra % 360) // 10), y=9)
            )
            retried = await claim_run(backend, run.extraction_id, retry=True)
            assert (
                await extract_run(backend, output, retried, tmp_path, config)
                == "completed"
            )
            assert current.last_error is None
            assert set(saved) == {measured.map_id, missing.map_id}
            assert saved[measured.map_id][0].measurement_id == flux.measurement_id
            assert saved[missing.map_id][0].time == start + timedelta(minutes=2)
            assert backend.fluxes.create_for_map.await_count == 2
            assert len(list(directory.glob("outcomes-*.jsonl"))) == 2

    asyncio.run(check())
