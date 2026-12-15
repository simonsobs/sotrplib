"""
All flag classes, and the pydantic type for a field that holds flags.
"""

from typing import Annotated, Any

from pydantic import BeforeValidator, Field

from sotrplib.flags.core import Flag
from sotrplib.flags.mapflags import MapFlag
from sotrplib.flags.sourceflags import BlindSearchFlag, ForcedPhotometryFlag

FLAG_CLASSES: tuple[type[Flag], ...] = (MapFlag, ForcedPhotometryFlag, BlindSearchFlag)
_BY_STAGE: dict[str, type[Flag]] = {
    c.model_fields["stage"].default: c for c in FLAG_CLASSES
}


def parse_flag(value: str, detail: str | None = None) -> Flag:
    """
    Return the flag of a string value, for example ``forced.fit_failed``.
    Raise ValueError if the stage or the code is not known.
    """
    stage, _, code = value.partition(".")
    if stage not in _BY_STAGE:
        raise ValueError(f"Unknown flag stage: {value!r}")
    return _BY_STAGE[stage](code=code, detail=detail)


def _from_str(value: Any) -> Any:
    return parse_flag(value) if isinstance(value, str) else value


AnyFlag = Annotated[
    Annotated[
        MapFlag | ForcedPhotometryFlag | BlindSearchFlag,
        Field(discriminator="stage"),
    ],
    BeforeValidator(_from_str),
]
"Pydantic type for a field that holds a flag of any class. Also accepts the string value."


def all_definitions() -> dict[str, tuple[str, str]]:
    """Map of each flag value to (severity name, description), for docs and lightcurvedb."""
    return {
        f"{c.model_fields['stage'].default}.{code}": (d.severity.name, d.description)
        for c in FLAG_CLASSES
        for code, d in c.definitions.items()
    }
