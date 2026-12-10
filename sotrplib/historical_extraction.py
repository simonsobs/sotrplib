"""Run historical forced photometry for a confirmed LightcurveDB source."""

import argparse
import asyncio
import json
import signal
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from lightcurvedb.config import Settings, get_backend
from lightcurvedb.models.historical_extraction import HistoricalExtractionRun
from lightcurvedb.models.mapcat import (
    DepthOneMap,
    PointingResidual,
    dec_to_index,
    ra_to_index,
)
from lightcurvedb.models.pointing import PointingModel
from lightcurvedb.storage.prototype.backend import Backend
from pydantic import BaseModel, Field
from structlog import get_logger

from sotrplib.config.forced_photometry import LmfitGaussianFitterConfig
from sotrplib.maps.database import RhoKappaMapReader
from sotrplib.outputs.lightcurvedb import LightcurveDBOutput
from sotrplib.sources.force import TwoDGaussianFitter
from sotrplib.sources.sources import MeasuredSource, RegisteredSource

log = get_logger()

DEFAULT_MAPCAT_CATALOG = "default"
DEFAULT_PHOTOMETRY_PRODUCT = "forced"


class ExtractionConfig(BaseModel, frozen=True):
    mapcat_catalog: str = Field(default=DEFAULT_MAPCAT_CATALOG, min_length=1)
    photometry_product: str = Field(default=DEFAULT_PHOTOMETRY_PRODUCT, min_length=1)
    thumbnail_half_width_arcmin: float = Field(default=10.0, gt=0, allow_inf_nan=False)


class ExtractionManifest(BaseModel):
    source_id: UUID
    ra: float
    dec: float
    before: datetime
    config: ExtractionConfig
    map_ids: list[UUID]
    maps_without_filtered_products: int


async def claim_run(
    backend: Backend, extraction_id: UUID | None, *, retry: bool = False
) -> HistoricalExtractionRun | None:
    """Claim one queued run using LightcurveDB's compare-and-update operation."""
    runs = backend.historical_extractions
    if runs is None or not callable(getattr(backend.fluxes, "create_for_map", None)):
        raise RuntimeError(
            "Historical extraction requires a transactional LightcurveDB"
        )

    if extraction_id is not None:
        run = await runs.get_run(extraction_id)
        if run is None:
            raise ValueError(f"Unknown historical extraction {extraction_id}")
        if retry:
            if run.status != "failed":
                raise ValueError(
                    f"Retry requires a failed run. Current status is {run.status}"
                )
            run = await runs.update_status(run, "queued")
            if run is None:
                return None
        candidates = [run] if run.status == "queued" else []
    else:
        candidates = await runs.list_runs("queued")

    for run in candidates:
        claimed = await runs.update_status(run, "running")
        if claimed is not None:
            return claimed
    return None


async def load_manifest(
    backend: Backend, run: HistoricalExtractionRun, path: Path, config: ExtractionConfig
) -> tuple[ExtractionManifest, dict[UUID, DepthOneMap]]:
    """Freeze the target and map IDs on the first attempt, then reuse them."""
    if path.exists():
        manifest = ExtractionManifest.model_validate_json(path.read_text())
        if (
            manifest.source_id != run.source_id
            or manifest.before != run.created_at
            or manifest.config != config
        ):
            raise ValueError("Run and configuration must match the existing manifest")
        return manifest, {}

    source = await backend.sources.get(run.source_id)
    if source.ra is None or source.dec is None:
        raise ValueError(f"Source {run.source_id} has no fixed sky position")
    records = await backend.maps.select_maps(
        DepthOneMap,
        end=run.created_at,
        time_binning="right-bound",
        tiles=[(ra_to_index(source.ra), dec_to_index(source.dec))],
    )
    maps = {row.map_id: row for row in records if row.rho_path and row.kappa_path}
    manifest = ExtractionManifest(
        source_id=run.source_id,
        ra=source.ra,
        dec=source.dec,
        before=run.created_at,
        config=config,
        map_ids=list(maps),
        maps_without_filtered_products=len(records) - len(maps),
    )
    pending = path.with_suffix(".tmp")
    pending.write_text(manifest.model_dump_json(indent=2) + "\n")
    pending.replace(path)
    return manifest, maps


def measure_map(
    row: DepthOneMap,
    position: SkyCoord,
    source_id: UUID,
    pointing_model: PointingModel | None,
    reader: RhoKappaMapReader,
    fitter: TwoDGaussianFitter,
) -> MeasuredSource | None:
    """Read a padded FITS cutout and fit only the confirmed source."""
    if not row.rho_path or not row.kappa_path:
        raise ValueError("Catalog record no longer has both filtered products")
    center = pointing_model.predict(position) if pointing_model else position
    # Leave room for the thumbnail's corners and pixel rounding.
    pad = 2 * fitter.thumbnail_half_width.to_value(u.rad)
    dec = center.dec.rad
    # A cap that reaches a pole spans all longitudes and uses the full map.
    sky_box = None
    if abs(dec) + pad < np.pi / 2:
        ra_span = np.arcsin(min(1.0, np.sin(pad) / np.cos(dec)))
        sky_box = (
            SkyCoord((center.ra.rad - ra_span) * u.rad, (dec - pad) * u.rad),
            SkyCoord((center.ra.rad + ra_span) * u.rad, (dec + pad) * u.rad),
        )

    input_map = reader.build_map_from_record(row)
    input_map.sky_box = sky_box
    try:
        input_map.build()
        weights = input_map.kappa
        pixel = weights.sky2pix([center.dec.rad, center.ra.rad])
        if not np.isfinite(pixel).all():
            return None
        y, x = np.rint(pixel).astype(int)
        if not (0 <= y < weights.shape[-2] and 0 <= x < weights.shape[-1]):
            return None
        if not np.isfinite(weights[y, x]) or input_map.hits[y, x] <= 0:
            return None

        input_map.finalize()
        target = RegisteredSource(ra=position.ra, dec=position.dec, source_id=source_id)
        (measurement,) = fitter.fit_sources(
            input_map, [target], pointing_model, show_progress=False
        )
        if input_map.time_mean is None:
            measurement.flags = [*(measurement.flags or []), "no_time_map"]
        return measurement
    finally:
        input_map.release()


async def process_map(
    backend: Backend,
    output: LightcurveDBOutput,
    row: DepthOneMap,
    source_id: UUID,
    position: SkyCoord,
    reader: RhoKappaMapReader,
    fitter: TwoDGaussianFitter,
) -> dict:
    pointing = await backend.maps.find(PointingResidual, map_id=row.map_id)
    measurement = await asyncio.to_thread(
        measure_map,
        row,
        position,
        source_id,
        pointing[0].residual_model if pointing else None,
        reader,
        fitter,
    )
    if measurement is None:
        return {"outcome": "no_coverage"}
    if (
        measurement.fit_failed
        or measurement.flux is None
        or not np.isfinite(measurement.flux.to_value(u.Jy))
        or measurement.thumbnail is None
    ):
        return {
            "outcome": "fit_failed",
            "flags": measurement.flags or [],
            "reason": measurement.fit_failure_reason,
        }
    midpoint = row.start_time + (row.stop_time - row.start_time) / 2
    converted = output.convert_measurement(
        measurement, source_id, map_time=Time(midpoint)
    )
    if converted is None:
        raise ValueError("Historical measurement does not have a band and tube")
    flux, cutout = converted
    if output.create_instruments:
        await output.create_missing_instruments(backend, [flux])
    measurement_id = await backend.fluxes.create_for_map(flux, cutout=cutout)
    return {"outcome": "measured", "measurement_id": str(measurement_id)}


async def existing_map_measurements(
    backend: Backend, source_id: UUID, config: ExtractionConfig
) -> dict[UUID, UUID]:
    """Look up usable flux by map for the configured catalog and product."""
    existing = {}
    for measurement in await backend.fluxes.get_all_for_source(source_id):
        if measurement.extra is None or not np.isfinite(measurement.flux):
            continue
        # Reviewed detections may carry only the map ID in their metadata.
        extra = {
            "mapcat_catalog": DEFAULT_MAPCAT_CATALOG,
            "photometry_product": DEFAULT_PHOTOMETRY_PRODUCT,
            **measurement.extra.model_dump(exclude_none=True),
        }
        if (
            extra.get("photometry_failure") is not None
            or extra.get("map_type") not in (None, "depth1_map")
            or extra["mapcat_catalog"] != config.mapcat_catalog
            or extra["photometry_product"] != config.photometry_product
        ):
            continue
        try:
            map_id = UUID(str(extra.get("map_id")))
        except ValueError:
            continue
        existing[map_id] = measurement.measurement_id
    return existing


async def extract_run(
    backend: Backend,
    output: LightcurveDBOutput,
    run: HistoricalExtractionRun,
    run_root: Path,
    config: ExtractionConfig,
) -> Literal["completed", "failed"]:
    """Process one map at a time and record the outcome of every attempt."""
    runs = backend.historical_extractions
    run_log = log.bind(
        extraction_id=str(run.extraction_id), source_id=str(run.source_id)
    )
    run_dir = run_root / str(run.extraction_id)
    run_log.info("historical_extraction.started", run_dir=str(run_dir))
    error = None
    totals: Counter[str] = Counter()
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest, maps = await load_manifest(
            backend, run, run_dir / "manifest.json", config
        )
        position = SkyCoord(manifest.ra * u.deg, manifest.dec * u.deg)
        reader = RhoKappaMapReader()
        fitter = LmfitGaussianFitterConfig(
            thumbnail_half_width=config.thumbnail_half_width_arcmin * u.arcmin
        ).to_forced_photometry(log=run_log)

        existing = await existing_map_measurements(backend, run.source_id, config)
        attempt = run.updated_at.strftime("%Y%m%dT%H%M%S%f")
        with (run_dir / f"outcomes-{attempt}.jsonl").open("x", buffering=1) as report:
            for map_id in manifest.map_ids:
                try:
                    if map_id in existing:
                        result = {
                            "outcome": "already_measured",
                            "measurement_id": str(existing[map_id]),
                        }
                    else:
                        row = maps.get(map_id)
                        if row is None:
                            (row,) = await backend.maps.find(DepthOneMap, map_id=map_id)
                        result = await process_map(
                            backend,
                            output,
                            row,
                            run.source_id,
                            position,
                            reader,
                            fitter,
                        )
                except Exception as exc:
                    result = {
                        "outcome": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    run_log.exception(
                        "historical_extraction.map_error", map_id=str(map_id)
                    )
                report.write(json.dumps({"map_id": str(map_id), **result}) + "\n")
                totals[result["outcome"]] += 1
        if totals["error"]:
            error = (
                f"{totals['error']} map(s) raised errors. See outcomes-{attempt}.jsonl"
            )
    except asyncio.CancelledError:
        await runs.update_status(run, "failed", last_error="Worker interrupted")
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        run_log.exception("historical_extraction.run_error")

    status = "failed" if error is not None else "completed"
    if await runs.update_status(run, status, last_error=error) is None:
        raise RuntimeError(
            f"Lost ownership of historical extraction {run.extraction_id}"
        )
    run_log.info("historical_extraction.finished", status=status, outcomes=dict(totals))
    return status


async def run_worker(args: argparse.Namespace, config: ExtractionConfig) -> int:
    settings = Settings()
    output = LightcurveDBOutput(
        settings,
        mapcat_catalog=config.mapcat_catalog,
        photometry_product=config.photometry_product,
    )
    if settings.backend_type not in ("postgres", "timescale"):
        raise ValueError("Historical extraction requires PostgreSQL or TimescaleDB")
    async with get_backend(settings, initialize=False) as backend:
        while True:
            run = await claim_run(backend, args.extraction_id, retry=args.retry)
            if run is None and args.extraction_id is not None:
                raise ValueError(
                    f"Extraction {args.extraction_id} could not be claimed"
                )
            status = (
                await extract_run(backend, output, run, args.run_root, config)
                if run is not None
                else None
            )
            if args.poll_seconds is None:
                return int(status == "failed")
            if run is None:
                await asyncio.sleep(args.poll_seconds)


async def run_cli(args: argparse.Namespace, config: ExtractionConfig) -> int:
    loop = asyncio.get_running_loop()
    worker = asyncio.create_task(run_worker(args, config))
    loop.add_signal_handler(signal.SIGTERM, worker.cancel)
    try:
        return await worker
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root", required=True, type=Path, help="Shared report directory"
    )
    parser.add_argument("--extraction-id", type=UUID, help="Claim this queued run")
    parser.add_argument(
        "--retry", action="store_true", help="Retry a failed explicit run"
    )
    parser.add_argument(
        "--poll-seconds", type=float, help="Keep checking for queued runs"
    )
    parser.add_argument("--mapcat-catalog", default=DEFAULT_MAPCAT_CATALOG)
    parser.add_argument("--photometry-product", default=DEFAULT_PHOTOMETRY_PRODUCT)
    parser.add_argument("--thumbnail-half-width-arcmin", type=float, default=10.0)
    args = parser.parse_args()
    if args.retry and args.extraction_id is None:
        parser.error("--retry requires --extraction-id")
    if args.poll_seconds is not None and (
        args.extraction_id is not None
        or not np.isfinite(args.poll_seconds)
        or args.poll_seconds <= 0
    ):
        parser.error(
            "--poll-seconds requires a positive interval and no explicit run ID"
        )
    try:
        config = ExtractionConfig(
            mapcat_catalog=args.mapcat_catalog.strip(),
            photometry_product=args.photometry_product.strip(),
            thumbnail_half_width_arcmin=args.thumbnail_half_width_arcmin,
        )
        return asyncio.run(run_cli(args, config))
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
