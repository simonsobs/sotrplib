# sotrplib
Simons Observatory Time Resolved Pipeline Library

sotrplib is a Python library for time-domain analysis of SO maps. Its classes
and functions read FITS maps and apply pre- and post-processing. They also do
forced photometry and a blind search for point sources, and write the results.

The package installs three commands:

- `sotrp`: runs the time-resolved pipeline on maps from a JSON config.
- `sotrp-coadd`: makes coadds of depth-1 maps and registers them in mapcat.
- `sotrp-historical-extract`: processes queued historical forced-photometry runs.

The `scripts/` directory has scripts that are not installed. Some scripts
write configs and SLURM jobs for the commands. Other scripts use the library
directly. See `scripts/end_to_end/` for a full pipeline run with socat and
lightcurvedb.

See [docs/overview.md](docs/overview.md) for the library modules, the
commands and the scripts, and [docs/](docs/README.md) for all documentation.

## Install

We like the package `uv` for managing packages and installing repos.
If you don't have it you can `pip install uv` or just pull it from their site 
`curl -LsSf https://astral.sh/uv/install.sh | sh`

sotrplib requires Python 3.12 or later and LightcurveDB 0.2 or later. Until
LightcurveDB 0.2 is released, install SOTRPLib with a matching local LightcurveDB
checkout. From the SOTRPLib directory, install both repositories together.

```
uv venv --python=3.12
source .venv/bin/activate
uv pip install -e '../lightcurvedb[map-tools,source-tools]' -e .
```

To install the development tools and run the full test suite, include the
`dev` and `prefect` extras by replacing the final `-e .` with
`-e '.[dev,prefect]'`.

The pre-commit hook formats your code with `ruff` when you commit. The tests
use `pytest`.

## Missing packages

`pyproject.toml` lists all the necessary packages. If a package is missing,
install it with `uv pip install [package]`. Then report the problem on the
GitHub [issue tracker](https://github.com/simonsobs/sotrplib/issues).

## Running the pipeline

The pipeline can be run with the `sotrp` command:

```
sotrp -c [path to config file]
```

The default config reads the source and map catalogs from LightcurveDB.

The config file is a JSON file with the settings for each part of the
pipeline. The top directory has example configs (`sample_*.json`).
`sotrplib/cli.py` reads the file into the `Settings` model
(`sotrplib/config/config.py`). The model makes the library objects and gives
them to a runner (`sotrplib/handlers/`). See
[docs/configuration.md](docs/configuration.md) for the config fields and the
examples.

- To make coadds, use the `sotrp-coadd` command (see
  [docs/coadding/](docs/coadding/overview.md)).
- To use the library in your own Python code, see [docs/act.md](docs/act.md).


### Setting up your source catalog (socat)

LightcurveDB provides the SOCat source catalog and its ingestion commands.
For example, `socat-act-fits` adds an ACT FITS catalog. The source catalog
also supports solar-system object ephemerides from JPL Horizons.

To run both catalogs on the processing server, initialize one SQLite file.

```
export socat_client_client_type=db
export LIGHTCURVEDB_BACKEND_TYPE=sqlite
export LIGHTCURVEDB_SQLITE_PATH=/path/to/transients.sqlite
lightcurvedb-setup
```

Then use one socat catalog in the config:

```
"source_catalogs": [
    {
        "catalog_type": "socat"
    }
],
```

The `socat` catalog type gets the type and the name of the database from the
environment variables.

You can also load a catalog file directly into a `RegisteredSourceCatalog`
(`sotrplib/source_catalog/core.py`). To do this, make a custom
`SourceCatalog` and add a config model for it. See
`sotrplib/source_catalog/source_catalog.py` for examples. We recommend the
socat database.

### Setting up your map catalog (mapcat)

You can give maps directly in the config, as in
`sample_read_unfiltered_map.json`. This is useful to test one map.

The map catalog stores metadata and product paths in the same LightcurveDB
installation. To add ACT depth-1 maps, set the map directory and ingest them.

```
export MAPCAT_DEPTH_ONE_PARENT=/path/to/depth1/maps
actingest --relative-to "$MAPCAT_DEPTH_ONE_PARENT" --glob '*/*_map.fits' --telescope act
updatesky
```

`sotrp-coadd` stores the coadd paths relative to a different root directory.
Thus, the coadds can be in a different directory from the depth-1 maps:

```
export MAPCAT_DEPTH_ONE_COADD_PARENT=/path/to/coadds
```

To read maps from mapcat, use the `mapcat_database` map generator in the
config:

```json
"maps": {
  "map_generator_type": "mapcat_database",
  "number_to_read": 1,
  "instrument": "SOLAT",
  "frequency": "f090",
  "array": "i6",
  "rerun": "True"
},
```

This example reads one f090 map of array i6. With `rerun`, it also reads a
map that the pipeline processed before.

### Pipeline outputs

There is no default output. Set the outputs in the config:

- `source_outputs`: the measured sources. The output types are `pickle`,
  `json`, `cutout`, `parquet`, `lightcurvedb` and `lightserve`.
- `map_outputs`: the map fields as FITS files.

For upload through `lightcurvefiller`, the `parquet` output writes catalog
matches to `*_sources.parquet` and observations to `*_lightcurves.parquet`.
Available thumbnails in `*_cutouts.parquet` use the same source UUID,
measurement UUID and assignment as their flux. The assignment codes are
0 for forced photometry, 1 for a blind detection awaiting crossmatch,
2 for a catalog-matched blind detection (including a flare), and 3 for
noise when `output_noise_candidates` is enabled.

Each Parquet measurement from a registered MapCat map includes the map UUID,
map type, catalog and photometry product. Set `mapcat_catalog` to the same name
used by the historical worker for these maps. Forced and blind measurements
default to `photometry_product=forced` and `blind_photometry_product=blind`.

SOCat and LightcurveDB share the same source UUID. The database, HTTP and
Parquet outputs preserve that UUID on flux measurements and cutouts. External
catalogs with string or integer keys supply them in `catalog_idx` to receive
stable UUIDs scoped to that catalog. Display names are stored separately.
For solar-system objects the measured coordinates
stay on the observations, and the source has no fixed position.
Unmatched detections use their source UUID when available, then the map
matcher's group UUID, then their measurement UUID. LightcurveFiller derives
candidate registration information from their flux rows.
Each noise detection uses its measurement UUID as its source UUID. If it
had a catalog match, the flux retains that UUID in `extra.catalog_source_id`.

The code for the outputs is in `sotrplib/outputs/`. The `pickle` output
(`PickleSerializer`) writes dictionaries of lists of `MeasuredSource`
objects. If you simulate sources, it also writes the `InjectedSource`
objects. A `MeasuredSource` contains the measurement and a cutout.

A `MeasuredSource` or a `RegisteredSource` can have a list of `CrossMatch`
objects (`sotrplib/sources/sources.py`). Each `CrossMatch` is a match to a
catalog. To find a source by its identifier (for example, in socat or
lightcurvedb), use `CrossMatch.catalog_idx`. Do not use
`CrossMatch.source_id`:

- `catalog_idx` is the unique, stable identifier of the source in the
  catalog (for example, a socat UUID).
- `source_id` can be a name (for example, "Ceres" for a solar-system
  object). It is not always unique.

### Historical forced photometry

Install the matching LightcurveDB checkout with historical extraction support
using the coordinated checkout command in [Install](#install). Run the worker
on a host with direct access to the same PostgreSQL or TimescaleDB instance as
LightServe and read access to the filtered depth-one FITS products. Set the
`LIGHTCURVEDB_*` connection variables and `MAPCAT_DEPTH_ONE_PARENT` on that host.
Use a persistent run directory shared by all worker instances.

```sh
sotrp-historical-extract --run-root /path/to/runs --poll-seconds 30
```

To run the worker in Docker, build the image from the SOTRPLib checkout with
the matching LightcurveDB checkout as a named build context.

```sh
docker buildx build --load --tag sotrplib-historical-worker \
  --build-context workspace-lightcurvedb=../lightcurvedb .
docker run --rm --env-file worker.env \
  -e MAPCAT_DEPTH_ONE_PARENT=/data/depth1 \
  --mount type=bind,src=/path/to/depth1,dst=/data/depth1,readonly \
  --mount type=volume,src=historical-extraction-runs,dst=/data/extraction-runs \
  sotrplib-historical-worker
```

Put the `LIGHTCURVEDB_*` settings in `worker.env` and use a database hostname
reachable from inside the container. Mount any absolute FITS paths recorded in
the catalog at those same paths inside the container.

The worker polls for extractions queued during novel-source review. To process one
queued run, omit `--poll-seconds` and optionally specify `--extraction-id RUN_UUID`.
The run directory records the source, the cutoff, and selected MapCat IDs in
`manifest.json`. Each attempt writes an `outcomes-*.jsonl` report. The worker
skips maps with usable flux already recorded for that source, catalog, and
photometry product. Match `--mapcat-catalog` and `--photometry-product` to
live processing when both should share measurement identity. A reviewed blind detection with only a map ID counts toward
the `default` catalog and `forced` product.

After resolving any file or database errors, requeue the failed run with
`POST /historical-extractions/RUN_UUID/retry` in LightServe. To retry directly
from the worker CLI, use `--extraction-id RUN_UUID --retry` with the same run
directory and worker settings. Once written, the manifest's map list is reused
on retry.

If an abrupt worker exit leaves a run in `running`, verify that the original
worker process has terminated. Connect to the worker's database with `psql`,
replace `RUN_UUID`, and compare and update the run using its observed timestamp.

```sql
\set run_id 'RUN_UUID'
SELECT updated_at AS running_updated_at
FROM historical_extraction_runs
WHERE extraction_id = :'run_id'::uuid AND status = 'running' \gset
```

If the lookup finds a running row, apply the status change in the same session.

```sql
UPDATE historical_extraction_runs
SET status = 'failed',
    last_error = 'Worker exited before finalizing the run',
    updated_at = GREATEST(clock_timestamp(), updated_at + INTERVAL '1 microsecond')
WHERE extraction_id = :'run_id'::uuid AND status = 'running'
    AND updated_at = :'running_updated_at'::timestamptz
RETURNING extraction_id, status, updated_at;
```

Retry the run after the update returns `failed`. If either statement finds no
row, check the run's current status before retrying.

### Run with prefect

[prefect](https://docs.prefect.io/v3/get-started) is a workflow orchestrator.
It has a web interface to monitor and run the pipeline.

1. Install the `prefect` extra:

   ```console
   uv sync --extra prefect
   source .venv/bin/activate
   ```

2. Run `sotrp` with the prefect runner:

   ```console
   export sotrp_runner=prefect
   sotrp -c [path to config file]
   ```

   You can also set `"runner": "prefect"` in the config file.

This procedure starts a temporary prefect server. To use a persistent server,
do these steps:

1. Start the server (see the
   [prefect docs](https://docs.prefect.io/v3/get-started/quickstart#open-source)):

   ```console
   prefect server start --host localhost --port 8484 --background
   ```

   The dashboard is at http://localhost:8484.

2. Set `PREFECT_API_URL` to the server. Use an environment variable:

   ```console
   PREFECT_API_URL=http://localhost:8484/api sotrp_runner=prefect sotrp -c [path to config file]
   ```

   Or use the prefect command:

   ```console
   prefect config set PREFECT_API_URL=http://localhost:8484/api
   ```

3. When you are done, stop the server:

   ```console
   prefect server stop
   ```

To run the prefect runner in a SLURM job, and to analyze all the bands of a
day in one job, see [Run `sotrp` with the prefect runner](docs/prefect.md).
To group the transient candidates across arrays and bands, see
[Map matching](docs/map_matching.md).
