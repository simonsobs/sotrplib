"""
Bit positions of the flags in the lightcurvedb ``flags`` mask (uint32).

Only BAD flags have a bit. lightcurvedb does not use a measurement that
has a bit set in binned lightcurves.

lightcurvedb keeps the bits, not the flag values. Thus a bit position is
permanent: do not move or reuse a bit. When a flag becomes BAD, give it a
free bit in the range of its stage. When a flag is removed or is no
longer BAD, move its bit to RETIRED_BITS.
"""

from collections.abc import Iterable

from sotrplib.flags.core import Flag, Severity
from sotrplib.flags.flags import parse_flag

FLAG_BITS: dict[str, int] = {
    # map: bits 0-7
    "map.no_hits": 0,
    "map.pointing_residuals_high": 1,
    # forced: bits 8-15
    "forced.outside_map": 8,
    "forced.nan_at_position": 9,
    "forced.bad_thumbnail": 10,
    "forced.fit_failed": 11,
    "forced.poor_fit": 12,
    # blind: bits 16-23
    "blind.failed_cuts": 16,
    "blind.nonfinite_flux": 17,
    "blind.low_local_snr": 18,
    # bits 24-31: free, for a new stage
}

RETIRED_BITS: frozenset[int] = frozenset()
"Bits that lightcurvedb data can have from a removed flag. Do not reuse them."


def _check_bits(bits: dict[str, int], retired: frozenset[int] = frozenset()) -> None:
    if len(set(bits.values())) != len(bits):
        raise ValueError("Two flags have the same bit")
    for value, bit in bits.items():
        if not 0 <= bit <= 31:
            raise ValueError(f"Bit of {value} is not in 0-31: {bit}")
        if bit in retired:
            raise ValueError(f"Bit of {value} is retired: {bit}")
        if parse_flag(value).severity != Severity.BAD:
            raise ValueError(f"Only BAD flags have a bit, not {value}")


_check_bits(FLAG_BITS, RETIRED_BITS)
_BY_BIT = {bit: value for value, bit in FLAG_BITS.items()}


def flag_mask(flags: Iterable[Flag]) -> int:
    """The lightcurvedb ``flags`` mask of these flags. Only BAD flags set a bit."""
    mask = 0
    for flag in flags:
        bit = FLAG_BITS.get(flag.value)
        if bit is not None:
            mask |= 1 << bit
    return mask


def flags_from_mask(mask: int) -> list[str]:
    """The flag values of the bits that are set in a lightcurvedb mask."""
    return [_BY_BIT[bit] for bit in sorted(_BY_BIT) if mask >> bit & 1]
