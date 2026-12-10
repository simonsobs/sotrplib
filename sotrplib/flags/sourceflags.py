"""
Flags of a source measurement: forced photometry and blind search.
"""

from typing import ClassVar, Literal

from sotrplib.flags.core import Flag, FlagDefinition, Severity


class ForcedPhotometryFlag(Flag):
    """Flags of a forced photometry measurement."""

    stage: Literal["forced"] = "forced"

    definitions: ClassVar[dict[str, FlagDefinition]] = {
        "outside_map": FlagDefinition(
            severity=Severity.BAD,
            description="The source position is outside the map.",
        ),
        "nan_at_position": FlagDefinition(
            severity=Severity.BAD,
            description="The map pixel at the source position is NaN.",
        ),
        "bad_thumbnail": FlagDefinition(
            severity=Severity.BAD,
            description="The thumbnail extraction failed, or the thumbnail has NaN pixels.",
        ),
        "fit_failed": FlagDefinition(
            severity=Severity.BAD,
            description="The fit did not converge. detail is the fitter message.",
        ),
        "poor_fit": FlagDefinition(
            severity=Severity.BAD,
            description="The goodness of fit is less than the threshold.",
        ),
        "wide_fit": FlagDefinition(
            severity=Severity.WARNING,
            description="The fit FWHM is more than wide_fit_fwhm_ratio beams "
            "(forced photometry config).",
        ),
        "nearby_source": FlagDefinition(
            severity=Severity.INFO,
            description="A catalog source is near. The fit position is fixed.",
        ),
    }


class BlindSearchFlag(Flag):
    """Flags of a blind search detection."""

    stage: Literal["blind"] = "blind"

    definitions: ClassVar[dict[str, FlagDefinition]] = {
        "failed_cuts": FlagDefinition(
            severity=Severity.BAD,
            description="The detection is outside the range of a sifter cut. "
            "detail is the cut name.",
        ),
        "nonfinite_flux": FlagDefinition(
            severity=Severity.BAD, description="The flux is not finite."
        ),
        "low_local_snr": FlagDefinition(
            severity=Severity.BAD,
            description="The SNR from the local thumbnail noise is less than the threshold.",
        ),
        "flare": FlagDefinition(
            severity=Severity.INFO,
            description="A catalog source is brighter than its catalog flux.",
        ),
        "unconfirmed": FlagDefinition(
            severity=Severity.INFO,
            description="The map matcher did not confirm the group of this detection.",
        ),
    }
