"""
Base classes of the quality flags.
"""

from collections.abc import Iterable
from enum import IntEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, computed_field, field_validator


class Severity(IntEnum):
    INFO = 0
    "A note. The measurement is good."
    WARNING = 1
    "The measurement is usable, but examine it before you use it."
    BAD = 2
    "The measurement is not valid."


class FlagDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    severity: Severity
    description: str


class Flag(BaseModel):
    """
    Base class of all flags. A subclass sets ``stage`` and ``definitions``.
    The severity and description of a flag come from ``definitions``.
    """

    model_config = ConfigDict(frozen=True)

    stage: str
    code: str
    detail: str | None = None
    "Optional context, for example the cut name or the mask name."

    definitions: ClassVar[dict[str, FlagDefinition]] = {}

    @field_validator("code")
    @classmethod
    def _known_code(cls, code: str) -> str:
        if code not in cls.definitions:
            raise ValueError(f"Unknown {cls.__name__} code: {code!r}")
        return code

    @computed_field
    @property
    def severity(self) -> Severity:
        return self.definitions[self.code].severity

    @property
    def description(self) -> str:
        return self.definitions[self.code].description

    @property
    def value(self) -> str:
        "The string that outputs write, for example ``forced.fit_failed``."
        return f"{self.stage}.{self.code}"

    def __str__(self) -> str:
        return self.value


def max_severity(flags: Iterable[Flag]) -> Severity | None:
    """The highest severity of the flags, or None if there are no flags."""
    return max((f.severity for f in flags), default=None)


def is_bad(flags: Iterable[Flag]) -> bool:
    return max_severity(flags) == Severity.BAD


def has_flag(flags: Iterable[Flag], value: "Flag | str") -> bool:
    """True if a flag has the value (``stage.code``) of ``value``. Ignores ``detail``."""
    value = value.value if isinstance(value, Flag) else value
    return any(f.value == value for f in flags)
