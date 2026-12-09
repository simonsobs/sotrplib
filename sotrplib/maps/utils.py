from typing import Literal

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from pixell import enmap

type Box = np.ndarray[
    tuple[Literal[2], Literal[2]], np.dtype[np.float64]
]  # shape (2,2): [[dec_min, ra_max],[dec_max, ra_min]] in radians


def sample_map_cubic(
    skymap: enmap.ndmap,
    position: tuple[float, float],
    *,
    divisor: enmap.ndmap | None = None,
    positive: bool = False,
) -> float | None:
    """Sample a map or pixelwise ratio at (Dec, RA) in radians."""
    pixel = skymap.sky2pix(position)
    if not np.all(np.isfinite(pixel)):
        return None
    y, x = np.rint(pixel).astype(int)
    # Pixell prefilters its full input for a cubic spline. Limit it to a
    # small finite patch around the sample even when the map is large.
    half = 8
    if y < half or x < half:
        return None
    section = (slice(y - half, y + half + 1), slice(x - half, x + half + 1))
    patch = skymap[section]
    if patch.shape != (2 * half + 1, 2 * half + 1):
        return None
    if divisor is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            patch = patch / divisor[section]
    if not np.all(np.isfinite(patch)) or (positive and np.any(patch <= 0)):
        return None
    return float(patch.at(np.asarray(position)[:, None], mode="spline", order=3)[0])


def sample_map_noise(
    skymap: enmap.ndmap,
    position: tuple[float, float],
    *,
    snr: enmap.ndmap | None = None,
    mode: Literal["spline", "nn"] = "spline",
) -> float | None:
    """Sample positive RMS, optionally forming it as flux / SNR on a local patch."""
    if mode == "spline":
        noise = sample_map_cubic(skymap, position, divisor=snr, positive=True)
        if noise is not None and np.isfinite(noise) and noise > 0:
            return noise

    # Keep the nearest valid map value at edges or when a patch is masked.
    coords = np.asarray(position)[:, None]
    noise = skymap.at(coords, mode="nn")[0]
    if snr is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            noise = noise / snr.at(coords, mode="nn")[0]
    return float(noise) if np.isfinite(noise) and noise > 0 else None


def skycoord_box_to_enmap_box(sky_box: tuple[SkyCoord, SkyCoord]) -> Box:
    """Convert a ``(lower_left, upper_right)`` SkyCoord box to a pixell enmap box.
    Convert to ICRS frame to use internally.
    ``sky_box[0]`` must be ``SkyCoord(ra=ra_min, dec=dec_min)`` and ``sky_box[1]``
    must be ``SkyCoord(ra=ra_max, dec=dec_max)``.  Wrap is inferred when
    ``sky_box[0].ra > sky_box[1].ra``.
    returned pixell box has the form ``[[dec_min, ra_max], [dec_max, ra_min]]`` in radians.
    """
    # make sure the input is in ICRS frame for internal use
    sky_box = tuple(s.transform_to("icrs") for s in sky_box)
    ra_min = sky_box[0].ra.to_value(u.rad)
    ra_max = sky_box[1].ra.to_value(u.rad)
    dec_min = sky_box[0].dec.to_value(u.rad)
    dec_max = sky_box[1].dec.to_value(u.rad)
    if ra_min > ra_max:
        return [[dec_min, ra_max], [dec_max, ra_min - 2 * np.pi]]
    return [[dec_min, ra_max], [dec_max, ra_min]]


def enmap_box_to_skycoord(raw_box: Box) -> tuple[SkyCoord, SkyCoord]:
    """Convert a pixell enmap box to a ``(lower_left, upper_right)`` SkyCoord tuple in icrs frame.

    pixell boxes have the form ``[[dec_min, ra_max], [dec_max, ra_min]]`` where
    ``ra_min`` may be negative for wrapping regions.
    Expected input is in radians.

    The returned tuple follows
    the ``ProcessableMap.sky_box`` convention:
    ``(SkyCoord(ra=ra_min, dec=dec_min), SkyCoord(ra=ra_max, dec=dec_max))``.
    For a wrapping region ``raw_box[1][1]`` is negative and SkyCoord normalises
    it to near 2π, so ``sky_box[0].ra > sky_box[1].ra`` signals the wrap.
    """
    return (
        SkyCoord(
            raw_box[1][1] * u.rad, raw_box[0][0] * u.rad, frame="icrs"
        ),  # (ra_min, dec_min)
        SkyCoord(
            raw_box[0][1] * u.rad, raw_box[1][0] * u.rad, frame="icrs"
        ),  # (ra_max, dec_max)
    )


def pixell_map_union(map1, map2, op=lambda a, b: a + b):
    """Create a new pixell map that is the union of map1 and map2.
    The new map will have the shape and wcs that covers both input maps.
    The pixel values will be combined using the provided operation.

    Args:
        map1: First input pixell map.
        map2: Second input pixell map.
        op: Function to combine pixel values (default is addition).

    """
    oshape, owcs = enmap.union_geometry([map1.geometry, map2.geometry])
    omap = enmap.zeros(map1.shape[:-2] + oshape[-2:], owcs, map1.dtype)
    omap.insert(map1)
    omap.insert(map2, op=op)
    return omap
