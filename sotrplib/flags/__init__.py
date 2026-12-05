"""
Quality flags for maps and source measurements.

Each flag is a member of a subclass of `Flag`. The flag value is a string
with a stage prefix, for example ``forced.fit_failed``. Outputs write the
string value. lightcurvedb gets the values in ``MeasurementMetadata.flags``
and a bit mask (see `FLAG_BITS`) in ``flags``.
"""

from .bits import FLAG_BITS, flag_mask, flags_from_mask
from .core import Flag, FlagDefinition, Severity, has_flag, is_bad, max_severity
from .filters import FlagFilter
from .flags import FLAG_CLASSES, AnyFlag, all_definitions, parse_flag
from .mapflags import MapFlag
from .sourceflags import BlindSearchFlag, ForcedPhotometryFlag

__all__ = [
    "FLAG_BITS",
    "FLAG_CLASSES",
    "AnyFlag",
    "BlindSearchFlag",
    "Flag",
    "FlagDefinition",
    "FlagFilter",
    "ForcedPhotometryFlag",
    "MapFlag",
    "Severity",
    "all_definitions",
    "flag_mask",
    "flags_from_mask",
    "has_flag",
    "is_bad",
    "max_severity",
    "parse_flag",
]
