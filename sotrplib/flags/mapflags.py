"""
Flags of a map.
"""

from typing import ClassVar, Literal

from sotrplib.flags.core import Flag, FlagDefinition, Severity


class MapFlag(Flag):
    """
    Flags from the map. A whole-map flag stays on the map and its MapResult;
    a BAD one also goes on each measurement from the map. A
    ``poor_weights_*`` flag goes only on the measurement at that position.
    """

    stage: Literal["map"] = "map"

    definitions: ClassVar[dict[str, FlagDefinition]] = {
        "no_hits": FlagDefinition(
            severity=Severity.BAD, description="The map has no hits."
        ),
        "no_time_map": FlagDefinition(
            severity=Severity.WARNING,
            description="The map has no time map. Source times use the map mean time.",
        ),
        "no_time_offset": FlagDefinition(
            severity=Severity.WARNING,
            description="The time maps are relative and the start time is not known. "
            "Source times are not absolute.",
        ),
        "units_from_config": FlagDefinition(
            severity=Severity.WARNING,
            description="BUNIT is not usable. The map uses the configured units.",
        ),
        "input_excluded": FlagDefinition(
            severity=Severity.INFO,
            description="The coadd does not include an input map that has a flag "
            "that input_flag_filter excludes. detail is the map and the flag.",
        ),
        "pointing_residuals_high": FlagDefinition(
            severity=Severity.BAD,
            description="The rms of the pointing model residuals is more than "
            "max_residual_rms_fwhm times the beam FWHM. The source positions "
            "and fluxes are not reliable.",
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
        "poor_weights_center": FlagDefinition(
            severity=Severity.WARNING,
            description="The weight at the source pixel is low.",
        ),
        "poor_weights_local": FlagDefinition(
            severity=Severity.WARNING,
            description="Many pixels near the source have low weights.",
        ),
        "poor_weights_extended": FlagDefinition(
            severity=Severity.WARNING,
            description="Many pixels in the region around the source have low weights.",
        ),
        "pointing_not_corrected": FlagDefinition(
            severity=Severity.WARNING,
            description="There are not sufficient pointing sources for a pointing model.",
        ),
    }
