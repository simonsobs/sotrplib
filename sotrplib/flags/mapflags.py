"""
Flags of a map.
"""

from typing import ClassVar, Literal

from sotrplib.flags.core import Flag, FlagDefinition, Severity


class MapFlag(Flag):
    """Flags of a map. Each measurement from the map also gets these."""

    stage: Literal["map"] = "map"

    definitions: ClassVar[dict[str, FlagDefinition]] = {
        "no_hits": FlagDefinition(
            severity=Severity.BAD, description="The map has no hits."
        ),
        "no_time_map": FlagDefinition(
            severity=Severity.WARNING,
            description="The map has no time map. Source times use the map mean time.",
        ),
        "units_from_config": FlagDefinition(
            severity=Severity.WARNING,
            description="BUNIT is not usable. The map uses the configured units.",
        ),
        "single_map_coadd": FlagDefinition(
            severity=Severity.INFO, description="The coadd has only one input map."
        ),
        "incomplete_coadd_times": FlagDefinition(
            severity=Severity.WARNING,
            description="One or more input maps of the coadd have no time maps.",
        ),
        "mask_not_applied": FlagDefinition(
            severity=Severity.WARNING,
            description="A configured mask is not applied. detail is the mask name.",
        ),
        "pointing_not_corrected": FlagDefinition(
            severity=Severity.WARNING,
            description="There are not sufficient pointing sources for a pointing model.",
        ),
    }
