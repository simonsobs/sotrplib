Quality flags
=============

A flag records a problem with a map or with a measurement. The pipeline
attaches flags to the map or to the source, and the outputs write them.
lightcurvedb gets the flags as text and as a bit mask.

The library code is in `sotrplib/flags/`:

| Module | Contents |
|---|---|
| `core.py` | `Severity`, `FlagDefinition`, the `Flag` base model, `max_severity`, `is_bad`, `has_flag` |
| `mapflags.py` | `MapFlag` |
| `sourceflags.py` | `ForcedPhotometryFlag`, `BlindSearchFlag` |
| `flags.py` | `FLAG_CLASSES`, `parse_flag`, `AnyFlag`, `all_definitions` |
| `bits.py` | `FLAG_BITS`, `RETIRED_BITS`, `flag_mask`, `flags_from_mask` |
| `filters.py` | `FlagFilter` |


What a flag is
--------------

A flag is a frozen pydantic model with these fields:

- `stage`: the step that sets the flag: `map`, `forced` or `blind`.
- `code`: the problem, for example `fit_failed`.
- `detail`: optional text, for example the lmfit message or a mask name.
- `severity`: `INFO`, `WARNING` or `BAD`. The flag class gives the severity
  of each code. Code that sets a flag cannot change the severity.

The value of a flag is `stage.code`, for example `forced.fit_failed`.
`str(flag)` gives the value. The outputs and the configs use the value.
The value does not include `detail`.

```python
from sotrplib.flags import ForcedPhotometryFlag, parse_flag

flag = ForcedPhotometryFlag(code="fit_failed", detail="max iterations")
str(flag)                         # "forced.fit_failed"
flag.severity                     # Severity.BAD
parse_flag("forced.fit_failed")   # the same flag, without detail
```

An unknown code gives a `ValidationError`. Thus, a config or an output
cannot contain a flag value that the library does not know.


Severity
--------

| Severity | Meaning | lightcurvedb bit |
|---|---|---|
| `INFO` | A note. The measurement is good. | No |
| `WARNING` | The measurement is usable. Examine it before you use it. | No |
| `BAD` | The measurement is not valid. | Yes |

`MeasuredSource.fit_failed` is `True` if the source has a `forced` flag
with `BAD` severity. Flags of the other stages do not change
`fit_failed`.


Where the flags are
-------------------

- Each source (`RegisteredSource` and `MeasuredSource`) has `flags`, a list
  of flags of all stages. Use `source.add_flag(flag)` and
  `source.has_flag("forced.wide_fit")`.
- Each map (`ProcessableMap`) has `flags`, a list of `MapFlag`. The map
  steps (build, preprocessors, coadd, pointing model) add to it.
- Each `MapResult` has `flags`, a copy of all the flags of its map. A later
  change will write these to the mapcat processing table.


### Map flags on the measurements

The measurements from a map get only the `BAD` flags of the map. The map
and its `MapResult` keep all the flags.

The `map.poor_weights_*` flags are different. They apply to one position.
Thus, forced photometry adds them only to the measurement at that position.


### Map flags on coadds

A coadd does not get the flags of its input maps. Use `input_flag_filter`
to remove flagged input maps from a coadd (see
[Remove flagged maps from a coadd](#remove-flagged-maps-from-a-coadd)).


Flag list
---------

`all_definitions()` gives each flag value with its severity and
description. The bit is the bit in the lightcurvedb mask (`FLAG_BITS`).

### Map flags (`map`)

| Flag | Severity | Bit | Description |
|---|---|---|---|
| `map.no_hits` | BAD | 0 | The map has no hits. |
| `map.pointing_residuals_high` | BAD | 1 | The rms of the pointing model residuals is more than `max_residual_rms_fwhm` times the beam FWHM. |
| `map.no_time_map` | WARNING | | The map has no time map. Source times use the map mean time. |
| `map.no_time_offset` | WARNING | | The time maps are relative and the start time is not known. |
| `map.units_from_config` | WARNING | | `BUNIT` is not usable. The map uses the configured units. |
| `map.incomplete_coadd_times` | WARNING | | One or more input maps of the coadd have no time maps. |
| `map.mask_not_applied` | WARNING | | A configured mask is not applied. `detail` is the mask name. |
| `map.poor_weights_center` | WARNING | | The weight at the source pixel is low. |
| `map.poor_weights_local` | WARNING | | Many pixels near the source have low weights. |
| `map.poor_weights_extended` | WARNING | | Many pixels in the region around the source have low weights. |
| `map.pointing_not_corrected` | WARNING | | There are not sufficient pointing sources for a pointing model. |
| `map.single_map_coadd` | INFO | | The coadd has only one input map. |
| `map.input_excluded` | INFO | | `input_flag_filter` removed an input map from the coadd. `detail` is the map and the flag. |

### Forced photometry flags (`forced`)

| Flag | Severity | Bit | Description |
|---|---|---|---|
| `forced.outside_map` | BAD | 8 | The source position is outside the map. |
| `forced.nan_at_position` | BAD | 9 | The map pixel at the source position is NaN. |
| `forced.bad_thumbnail` | BAD | 10 | The thumbnail extraction failed, or the thumbnail has NaN pixels. |
| `forced.fit_failed` | BAD | 11 | The fit did not converge. `detail` is the fitter message. |
| `forced.poor_fit` | BAD | 12 | The goodness of fit is less than the threshold. |
| `forced.wide_fit` | WARNING | | The fit FWHM is more than `wide_fit_fwhm_ratio` beams. |
| `forced.nearby_source` | INFO | | A catalog source is near. The fit position is fixed. |

### Blind search flags (`blind`)

The sifter and the map matcher do not set these flags yet.

| Flag | Severity | Bit | Description |
|---|---|---|---|
| `blind.failed_cuts` | BAD | 16 | The detection is outside the range of a sifter cut. `detail` is the cut name. |
| `blind.nonfinite_flux` | BAD | 17 | The flux is not finite. |
| `blind.low_local_snr` | BAD | 18 | The SNR from the local thumbnail noise is less than the threshold. |
| `blind.flare` | INFO | | A catalog source is brighter than its catalog flux. |
| `blind.unconfirmed` | INFO | | The map matcher did not confirm the group of this detection. |


Flags in lightcurvedb
---------------------

lightcurvedb gets the flags of each measurement in two forms:

1. `extra.flags` (`MeasurementMetadata.flags`): the values of all the
   flags, as text, for example `["forced.wide_fit", "map.no_hits"]`.
   lightcurvedb keeps this text as metadata only.
2. `flags`: an unsigned 32-bit mask. Each `BAD` flag sets one bit. The
   cutout of the measurement gets the same mask.

sotrplib writes `flag_overrides` as 0. An operator can set a bit in
`flag_overrides` later to cancel the flag at the same bit.

lightcurvedb uses the mask to select measurements:

- A measurement is flagged if `flags & ~flag_overrides` is not 0.
- Binned lightcurves (daily, weekly and 30-day) do not use flagged
  measurements.
- Unbinned lightcurves give all the measurements, with both masks.

Only `BAD` flags set a bit. Thus, an `INFO` or a `WARNING` flag does not
remove a measurement from the binned lightcurves.


### Bit positions

`FLAG_BITS` in `sotrplib/flags/bits.py` gives the bit of each `BAD` flag.
Each stage has a range of bits:

| Bits | Stage |
|---|---|
| 0-7 | `map` |
| 8-15 | `forced` |
| 16-23 | `blind` |
| 24-31 | Free, for a new stage |

Use `flag_mask()` to make a mask and `flags_from_mask()` to read one:

```python
from sotrplib.flags import flag_mask, flags_from_mask

flag_mask(source.flags)    # for example 2048
flags_from_mask(2048)      # ["forced.fit_failed"]
```

Do not move or reuse a bit. lightcurvedb keeps the bit, not the flag
value. If you move a bit, the old measurements get the wrong flag.

sotrplib does these checks when it imports `sotrplib.flags`:

- Two flags do not have the same bit.
- Each bit is in the range 0-31.
- Only `BAD` flags have a bit.
- No flag has a bit in `RETIRED_BITS`.

A unit test also makes sure that each `BAD` flag has a bit.


### Change the severity of a flag

The bits must agree with the severities. Do these steps:

1. If a flag becomes `BAD`, give it a free bit in the range of its stage.
2. If a flag is no longer `BAD`, remove it from `FLAG_BITS`.
3. If you remove a flag from `FLAG_BITS`, add its bit to `RETIRED_BITS`.
   Old measurements in lightcurvedb can have this bit.

Step 3 is necessary only after lightcurvedb has measurements with the bit.
Before that, you can change `FLAG_BITS` without a retired bit.


Select the measurements in an output
------------------------------------

All the outputs write the flags. By default, the outputs write all the
measurements. Use `flag_filter` to remove flagged measurements from an
output.

| Output | Flags in the output | `flag_filter` |
|---|---|---|
| `lightcurvedb` | `extra.flags` and the `flags` mask, on measurements and cutouts | Yes |
| `lightserve` | `extra.flags` and the `flags` mask, on measurements and cutouts | Yes |
| `parquet` | lightcurves: `extra` (`{"flags": [...]}`) and `flags`; cutouts: `flags`; both with `flag_overrides` 0 | Yes |
| `pickle`, `json` | The full flag models, with `detail` and `severity` | No |

`flag_filter` is a `FlagFilter` with two fields:

- `exclude_severity`: remove a measurement with a flag of this severity or
  a higher severity. The value is `info`, `warning` or `bad` (any case).
- `exclude_flags`: remove a measurement with one of these flag values.

A measurement that matches one of the two fields is removed. Each output
has its own filter. The default filter removes nothing.

This example writes all the measurements to the parquet files, and only
the measurements without a `BAD` flag to lightcurvedb:

```json
"source_outputs": [
    {"output_type": "parquet", "directory": "./parquet"},
    {
        "output_type": "lightcurvedb",
        "flag_filter": {"exclude_severity": "bad"}
    }
]
```

This example removes measurements with a wide fit or with poor weights at
the source pixel:

```json
"flag_filter": {
    "exclude_flags": ["forced.wide_fit", "map.poor_weights_center"]
}
```

Do not remove `BAD` measurements from lightcurvedb if you want to examine
them later. lightcurvedb removes them from the binned lightcurves with the
mask, and keeps them in the unbinned lightcurves.

The `lightcurvedb` output writes `excluded_by_flags` in its
`lightcurvedb.output.completed` log event. This is the number of
measurements that the filter removed.


Remove flagged maps from a coadd
--------------------------------

The coadder configs (`rhokappa` and `intensity`) have `input_flag_filter`,
also a `FlagFilter`. The coadder does not add an input map that the filter
removes. The default filter removes nothing.

```json
"coadder": {
    "coadd_type": "rhokappa",
    "input_flag_filter": {
        "exclude_severity": "bad",
        "exclude_flags": ["map.no_time_offset"]
    }
}
```

For each map that the filter removes:

- The coadd gets a `map.input_excluded` flag. `detail` is the `map_id` and
  the flag, for example `0193...: map.no_time_offset`.
- `sotrp-coadd` puts the map in the failed maps. If `track_processing` is
  on, the mapcat status of the map is `failed`.

The coadders examine each map after they build it. `stream_coadd()`
(`sotrp-coadd`) examines each map after the preprocessors, so the flags
of the preprocessors also apply. If the filter removes all the input maps,
there is no coadd.


Settings that set flags
-----------------------

Some flags use a threshold from the config:

| Flag | Setting | Config |
|---|---|---|
| `map.pointing_residuals_high` | `max_residual_rms_fwhm` (default 1.0; `null` turns off the check) | `pointing_residual` (`mean`, `median`, `polynomial`) |
| `forced.wide_fit` | `wide_fit_fwhm_ratio` (default 3.0; `null` turns off the check) | `forced_photometry` and `pointing_provider` (`lmfit` types) |

The rms of the pointing residuals is `hypot(stddev_ra_offset,
stddev_dec_offset)` of the pointing model. The beam FWHM comes from
`get_fwhm()` for the band, the array and the instrument of the map.


Add a flag
----------

1. Add a `FlagDefinition` to the `definitions` of the flag class (for
   example `MapFlag` in `mapflags.py`). Give a severity and a
   description.
2. Set the flag in the pipeline step, for example
   `input_map.add_flag(MapFlag(code="my_code"))`.
3. If the severity is `BAD`, add the flag to `FLAG_BITS` with a free bit
   in the range of its stage.
4. Add the flag to the flag list on this page.

To add a new stage, add a module with a new `Flag` subclass. Then add the
class to `FLAG_CLASSES` and `AnyFlag` in `flags.py`, and give the stage a
bit range in `FLAG_BITS`.
