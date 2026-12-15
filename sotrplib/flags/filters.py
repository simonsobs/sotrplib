"""
Select measurements or maps by their flags, for example in an output or
for the input maps of a coadd.
"""

from collections.abc import Iterable
from typing import Any, TypeVar

from pydantic import BaseModel, field_validator

from sotrplib.flags.core import Flag, Severity
from sotrplib.flags.flags import parse_flag

T = TypeVar("T")


class FlagFilter(BaseModel):
    """
    Exclude measurements (or maps) by flag severity or flag value. The
    default excludes nothing.
    """

    exclude_severity: Severity | None = None
    "Exclude a measurement with a flag of this severity or higher (INFO, WARNING, BAD)."
    exclude_flags: list[str] = []
    "Exclude a measurement with a flag of one of these values, for example forced.wide_fit."

    @field_validator("exclude_severity", mode="before")
    @classmethod
    def _severity_from_name(cls, value: Any) -> Any:
        return Severity[value.upper()] if isinstance(value, str) else value

    @field_validator("exclude_flags")
    @classmethod
    def _known_flags(cls, values: list[str]) -> list[str]:
        for value in values:
            parse_flag(value)
        return values

    def rejecting(self, flags: Iterable[Flag]) -> Flag | None:
        """The first flag that the filter excludes, or None."""
        for flag in flags:
            if (
                self.exclude_severity is not None
                and flag.severity >= self.exclude_severity
            ):
                return flag
            if flag.value in self.exclude_flags:
                return flag
        return None

    def keep(self, flags: Iterable[Flag]) -> bool:
        """True if a measurement with these flags passes the filter."""
        return self.rejecting(flags) is None

    def apply(self, sources: Iterable[T]) -> list[T]:
        """The sources (objects with a ``flags`` list) that pass the filter."""
        return [s for s in sources if self.keep(s.flags)]
