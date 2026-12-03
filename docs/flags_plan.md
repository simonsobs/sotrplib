Plan: quality flags
===================

Status: draft, branch `flags`. Remove this file or move it into the docs
before the last PR merges.


Goal
----

Today, sotrplib records problems in four different ways:

- free-text `fit_failure_reason` strings on `MeasuredSource`;
- a `failure_reason` string on the lmfit fit parameters;
- an untyped `flags: list[str]` on `RegisteredSource` (`nearby_source`,
  `wide_fit`, `poor_weights_*`, and the socat `monitored` flag);
- structlog warnings and errors only, with nothing attached to the map
  or source.

The only record of most map problems is in the log. lightcurvedb sees none
of this.

This plan replaces these with a small, documented set of flags. Each flag
is a pydantic model with a stage, a code, a severity and a description.
Sources and map results keep a list of flags. Outputs write the flag
values, and lightcurvedb ingests them into `MeasurementMetadata.flags`.


Design (package `sotrplib/flags/`)
----------------------------------

| Module | Contents |
|---|---|
| `core.py` | `Severity`, `FlagDefinition`, the `Flag` base model, `max_severity`, `is_bad` |
| `mapflags.py` | `MapFlag` |
| `sourceflags.py` | `ForcedPhotometryFlag`, `BlindSearchFlag` |
| `flags.py` | `FLAG_CLASSES`, `parse_flag`, `AnyFlag`, `all_definitions` |

`sotrplib.flags` exports all of these names. A new stage gets a new
module, for example `pointingflags.py`, and an entry in `flags.py`.

- `Severity`: `INFO` (a note), `WARNING` (usable, examine first),
  `BAD` (not valid).
- `Flag`: frozen pydantic model with the fields `stage`, `code` and
  `detail` (optional context, for example a cut name or a mask name).
  `severity` is a computed field, and `description` is a property. Both
  come from the `definitions` table of the subclass, so all code that
  sets a flag gets the same severity.
- Subclasses set `stage` as a `Literal` (`"map"`, `"forced"`, `"blind"`)
  and a `definitions: ClassVar[dict[str, FlagDefinition]]`. An unknown
  code gives a `ValidationError`.
- Usage: `source.flags.append(ForcedPhotometryFlag(code="fit_failed", detail=result.message))`.
- `str(flag)` gives `stage.code`, for example `forced.fit_failed`. This
  is the string that lightcurvedb gets.
- `AnyFlag`: discriminated union on `stage`, for `list[AnyFlag]` fields.
  It accepts a model, a dict, or the string value. Parquet and JSON
  outputs can keep the full model, with `detail` and `severity`.
- `all_definitions()` gives each value with its severity and
  description, for a docs table or a lightcurvedb flags table.

lightcurvedb `MeasurementMetadata.flags` is `list[str]`, so it does not
get `detail`. If lightcurvedb must keep `detail`, ask for
`MeasurementMetadata.flags` to accept objects.


Flag set and where it comes from
--------------------------------

### MapFlag

| Flag | Sev. | Replaces |
|---|---|---|
| `map.no_hits` | BAD | `build_map` returns None (`handlers/base.py:117`) |
| `map.no_time_map` | WARN | `*.time_offset.none` warnings (`maps/core.py:615,745,956,1146`) |
| `map.units_from_config` | WARN | `map.units_from_bunit.*` warnings (`maps/core.py:810-822`) |
| `map.single_map_coadd` | INFO | `*.coadd.single_map_warning` (`maps/map_coadding.py`) |
| `map.incomplete_coadd_times` | WARN | `CoaddedRhoKappaMap.update_times.no_time_*` errors (`maps/core.py:1286-1315`) |
| `map.mask_not_applied` | WARN | `AsteroidMasker`, `EdgeMask`, `GalaxyMask` errors (`maps/preprocessor.py:129,170,330,362`) |
| `map.pointing_not_corrected` | WARN | pointing model with too few sources (check `maps/pointing.py`) |

### ForcedPhotometryFlag

| Flag | Sev. | Replaces |
|---|---|---|
| `forced.outside_map` | BAD | `source_outside_map_bounds` (`sources/forced_photometry.py:700`) |
| `forced.nan_at_position` | BAD | `source_position_has_nan_pix` (`:686`) |
| `forced.bad_thumbnail` | BAD | `extract_thumbnail_failed`, `flux_thumb_has_nan` (`:737,744`) |
| `forced.fit_failed` | BAD | `lmfit_not_available`, `lmfit_fit_error`, `lmfit_fit_failed` (`:326-340`) |
| `forced.poor_fit` | BAD | `goodness_of_fit_below_threshold` (`:785`) |
| `forced.wide_fit` | WARN | `"wide_fit"` string (`:806`) |
| `forced.poor_weights_center/local/extended` | WARN | `POOR_WEIGHTS_*` strings (`maps/weights.py:17-19`) |
| `forced.nearby_source` | INFO | `"nearby_source"` string (`sources/force.py:257`) |

### BlindSearchFlag

| Flag | Sev. | Replaces |
|---|---|---|
| `blind.failed_cuts` | BAD | `get_cut_decision` (`sifter/crossmatch.py:435`); now only a debug log |
| `blind.nonfinite_flux` | BAD | non-finite flux branch to noise (`sifter/crossmatch.py:369`) |
| `blind.low_local_snr` | BAD | local-SNR reject to noise (`sifter/crossmatch.py:575`) |
| `blind.flare` | INFO | `sift.source_crossmatch.flare_alert` (`sifter/crossmatch.py:358`) |
| `blind.poor_weights` | WARN | none yet; use `poor_weights_flag` on blind candidates (see Galactic leak) |
| `blind.unconfirmed` | INFO | group not confirmed by the map matcher (`sifter/map_matching.py`) |

These are 23 flags. The `fit_method`, `measurement_type` and
`source_type` fields stay as they are; they are not flags.


Data model changes
------------------

1. `MeasuredSource.flags: list[AnyFlag] = []`. Add
   `add_flag(flag)`, which ignores a flag that is already in the list.
2. `MeasuredSource.fit_failed` becomes a read-only property:
   `is_bad(self.flags)`. Keep the constructor argument for one release
   with a deprecation warning. Remove `fit_failure_reason` and
   `FitParams.failure_reason`. The lmfit error message goes to the log
   only.
3. Catalog flags are not quality flags. Move the socat `monitored` flag
   to its own field (`RegisteredSource.monitored: bool`), or to
   `catalog_flags: list[str]`. Then `RegisteredSource.flags` holds only
   `AnyFlag`.
4. `ProcessableMap.flags: list[MapFlag] = []`. The map steps add to it.
   `MapResult.flags` copies it in `analyze_map`.
5. `add_map_flags(sources, map_flags)` adds the map flags to each
   measurement at output time. This gives each lightcurvedb row the
   flags of its map, because lightcurvedb has no map table.


Output changes
--------------

- lightcurvedb (`outputs/lightcurvedb.py:218`): today the code sends
  `extra={"map_id": ...}`. `FluxMeasurement.extra` is a
  `MeasurementMetadata`, which has only `flags`. Pydantic ignores
  `map_id`, so lightcurvedb gets `flags=[]` and no `map_id`. Send
  `MeasurementMetadata(flags=[str(f) for f in source.flags])`. For
  `map_id`, open a lightcurvedb issue to add it to `MeasurementMetadata`.
- parquet: add a `flags` column (`list<string>`) to the sources and
  lightcurve tables. Remove `fit_failed` and `fit_failure_reason`
  columns, or derive them from `flags` for one release.
- lightserve: same as lightcurvedb.
- Do not drop BAD measurements in the outputs. lightcurvedb and the
  viewer select on flags.


Log rules after the change
--------------------------

- When code sets a flag, log one event at `info` (map flags) or `debug`
  (source flags) with `flag=str(flag)`. Do not log the same problem
  again at `warning`.
- Use `warning` and `error` only for problems that do not attach to a
  map or a source: configuration, missing catalogs, network, database.
  For example, `socat.*.no_sources_in_map`, `AsteroidMasker.init.socat_unavailable`
  and the `lightcurvedb.output.skipping_*` events stay as log events.
- An exception in `analyze_map` continues to set the mapcat status to
  `failed`. A flag is not necessary, because there is no output.


PR sequence
-----------

Each step is a separate PR.

1. The `sotrplib/flags/` package and unit tests (this branch).
2. `MeasuredSource.flags` as `list[AnyFlag]`, `fit_failed` property,
   socat `monitored` moves out. Forced photometry sets
   `ForcedPhotometryFlag`. Update `sims/sim_utils.py:378`.
3. Outputs: lightcurvedb `MeasurementMetadata`, parquet `flags` column,
   lightserve.
4. `ProcessableMap.flags`, `MapResult.flags`, map flags from build,
   coadd, preprocessors and pointing; `add_map_flags` at output.
5. Sifter and map matcher set `BlindSearchFlag`. Noise candidates keep
   their flags, so the output can show the reject reason.
6. Log cleanup: remove warnings that a flag now replaces. Add a docs
   page with the flag table, made from `all_definitions()`.


Open questions
--------------

1. Value format: `forced.fit_failed` (stage prefix) or `fit_failed`
   (flat)? The prefix is clearer in lightcurvedb, but it changes the
   current strings `wide_fit`, `nearby_source` and `poor_weights_*`.
2. Is `forced.poor_fit` BAD (as today, the fit is marked failed) or
   WARNING (keep the flux)?
3. `blind.failed_cuts` and `map.mask_not_applied` put the cut name or
   mask name in `detail`. Is this sufficient, or must lightcurvedb
   select on it (see the `detail` note in the design)?
4. Must map flags go on each measurement, or into mapcat? Map flags in
   mapcat let the map viewer show them, but lightcurvedb does not read
   mapcat.
5. Does lightcurvedb want a controlled vocabulary (a flags table with
   descriptions)? `all_definitions()` can give it.
