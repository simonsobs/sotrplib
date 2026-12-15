"""
Stacking of per-map source stamps into time-binned stacked stamps.

The workflow is:

1. ``Stacker.stamp`` cuts flux and ivar thumbnails around each source from every
   map returned by the reader, recording the time at the source position.
2. A ``TimeBinning`` (e.g. ``LinearBinning`` or ``LogBinning``) defines the bin
   edges in time.
3. A ``StackingMethod`` (e.g. ``InverseVarianceStacking``) combines the stamps
   falling in each bin, producing one ``StackedStamp`` per bin, i.e. a stacked
   light curve with associated stamps for each source.
4. Optionally, ``force_stacks`` measures the flux of each source in each
   ``StackedStamp`` with the forced photometry fit (``gaussian_fit``). It
   gives one ``MeasuredSource`` for each source and time bin.
   ``StackedStampMap`` gives a ``StackedStamp`` to the fit as a
   ``ProcessableMap``.
"""

import datetime
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import structlog
from astropy import units as u
from astropy.time import Time
from pixell import enmap, reproject
from structlog.types import FilteringBoundLogger

from sotrplib.maps.core import (
    ProcessableMap,
)
from sotrplib.maps.database import (
    MapCatDatabaseReader,
)
from sotrplib.maps.preprocessor import MapPreprocessor
from sotrplib.sources.forced_photometry import gaussian_fit
from sotrplib.sources.sources import MeasuredSource, RegisteredSource


def _as_utc(time: datetime.datetime) -> datetime.datetime:
    """
    Convert a datetime to UTC.

    Parameters
    ----------
    time : datetime.datetime
        The time to convert. Naive datetimes are assumed to already be in UTC;
        timezone-aware datetimes are converted to the same instant in UTC.

    Returns
    -------
    time : datetime.datetime
        The time as a timezone-aware UTC datetime.
    """
    if time.tzinfo is None:
        return time.replace(tzinfo=datetime.UTC)
    return time.astimezone(datetime.UTC)


class TimeBinning(ABC):
    """
    Abstract base class for time binning schemes used when stacking.

    Subclasses define the bin edges via ``edges``. Stamps are assigned to bins
    with ``np.digitize``, so bin ``k`` covers ``[edges[k], edges[k + 1])``.
    Stamps with times before the first edge or at/after the last edge are
    not included in any bin.
    """

    @abstractmethod
    def edges(
        self,
    ) -> np.ndarray:
        """
        Compute the bin edges.

        Returns
        -------
        edges : np.ndarray
            Monotonically increasing bin edges in unix time (seconds, UTC).
            ``len(edges) - 1`` is the number of bins.
        """


@dataclass
class LinearBinning(TimeBinning):
    """
    Time binning with bins of constant width.

    The last bin is truncated at ``end`` if ``end - start`` is not a multiple
    of ``step``, so it may be shorter than the others. ``start`` and ``end``
    are converted to UTC; naive datetimes are assumed to be UTC.

    Parameters
    ----------
    start : datetime.datetime
        The start time of the first bin.
    end : datetime.datetime
        The end time of the last bin.
    step : datetime.timedelta
        The width of each bin.

    Raises
    ------
    ValueError
        If start is not before end, or if step is not positive.
    """

    start: datetime.datetime
    end: datetime.datetime
    step: datetime.timedelta

    def __post_init__(self):
        """
        Validate the binning parameters.

        Raises
        ------
        ValueError
            If start is not before end, or if step is not positive.
        """
        self.start = _as_utc(self.start)
        self.end = _as_utc(self.end)

        if self.start >= self.end:
            raise ValueError("start must be before end")
        if self.step.total_seconds() <= 0:
            raise ValueError("step must be > 0")

    def edges(
        self,
    ) -> np.ndarray:
        """
        Compute evenly spaced bin edges from start to end.

        Returns
        -------
        edges : np.ndarray
            Bin edges in unix time (seconds), starting at ``start`` and
            ending at ``end``.
        """
        # Step with datetime arithmetic, which is exact to the microsecond, so
        # float rounding cannot add a spurious near-zero-width bin at the end.
        edges = []
        t = self.start
        while t < self.end:
            edges.append(t)
            t += self.step
        edges.append(self.end)  # Allow for last bin to be short
        return np.array([e.timestamp() for e in edges])


@dataclass
class LogBinning(TimeBinning):
    """
    Time binning with geometrically growing bin widths.

    The bin widths are ``first``, ``first * base``, ``first * base**2``, ...
    measured from ``start``. The last bin is truncated at ``end``. ``start``
    and ``end`` are converted to UTC; naive datetimes are assumed to be UTC.
    For example, ``first=2 days`` and ``base=2`` gives bins of 2, 4, 8, ... days.

    Parameters
    ----------
    start : datetime.datetime
        The start time of the first bin.
    end : datetime.datetime
        The end time of the last bin.
    base : int, optional
        The factor by which each bin is wider than the previous one.
        Default is 2.
    first : datetime.timedelta | None, optional
        The width of the first bin. If None, it is set to ``base`` days.

    Raises
    ------
    ValueError
        If start is not before end, if first is not positive, or if base is
        less than 2.
    """

    start: datetime.datetime
    end: datetime.datetime
    base: int = 2
    first: datetime.timedelta | None = None

    def __post_init__(self):
        """
        Fill in the default first bin width and validate the binning parameters.

        Raises
        ------
        ValueError
            If start is not before end, if first is not positive, or if base
            is less than 2.
        """
        self.start = _as_utc(self.start)
        self.end = _as_utc(self.end)

        if self.first is None:
            self.first = self.base * datetime.timedelta(days=1)

        if self.start >= self.end:
            raise ValueError("start must be before end")

        if self.first.total_seconds() <= 0:
            raise ValueError("first must be > 0")

        if self.base < 2:
            raise ValueError("base must be >= 2")

    def edges(
        self,
    ) -> np.ndarray:
        """
        Compute geometrically spaced bin edges from start to end.

        Returns
        -------
        edges : np.ndarray
            Bin edges in unix time (seconds), starting at ``start`` and
            ending at ``end``.
        """
        # Step with datetime arithmetic, which is exact to the microsecond, so
        # float rounding cannot add a spurious near-zero-width bin at the end.
        edges = [self.start]
        width = self.first
        while edges[-1] < self.end:
            edges.append(min(edges[-1] + width, self.end))
            width *= self.base
        return np.array([e.timestamp() for e in edges])


class Stamps:
    """
    Flux stamps, ivar stamps, and times for a single source, one entry per map.

    The three lists are aligned: ``flux_stamps[k]``, ``ivar_stamps[k]`` and
    ``times[k]`` all come from the same map.

    Parameters
    ----------
    flux_stamps : list[enmap.ndmap]
        Flux stamps for the source.
    ivar_stamps : list[enmap.ndmap]
        Inverse variance stamps for the source.
    times : list[datetime.datetime]
        Time of each stamp at the source position (UTC). Entries may be
        NaN if the map has no valid time at the source position (a time
        that is not finite, or not more than zero); these are removed by
        ``clean_stamps``.

    Attributes
    ----------
    flux_stamps : list[enmap.ndmap]
        Flux stamps for the source.
    ivar_stamps : list[enmap.ndmap]
        Inverse variance stamps for the source.
    times : list[datetime.datetime]
        Time of each stamp at the source position (UTC).
    """

    def __init__(
        self,
        flux_stamps: list[enmap.ndmap],
        ivar_stamps: list[enmap.ndmap],
        times: list[datetime.datetime],
    ):
        self.flux_stamps = flux_stamps
        self.ivar_stamps = ivar_stamps
        self.times = times

    def get_items(self, indices: list[int]) -> "Stamps":
        """
        Select a subset of the stamps.

        Parameters
        ----------
        indices : list[int]
            Indices of the stamps to keep.

        Returns
        -------
        stamps : Stamps
            A new Stamps object containing only the selected entries.
        """
        return Stamps(
            flux_stamps=[self.flux_stamps[i] for i in indices],
            ivar_stamps=[self.ivar_stamps[i] for i in indices],
            times=[self.times[i] for i in indices],
        )


class StackedStamp:
    """
    A stacked flux stamp and ivar stamp for a single source in one time bin.

    Bins with no usable stamps are represented by a StackedStamp with
    ``n_stamps == 0``, NaN flux, and zero ivar, so that every source has one
    entry per time bin.

    Parameters
    ----------
    flux : enmap.ndmap
        The stacked flux stamp.
    ivar : enmap.ndmap
        The inverse variance of the stacked flux stamp.
    t_start : datetime.datetime
        The start edge of the time bin (UTC).
    t_end : datetime.datetime
        The end edge of the time bin (UTC).
    t_mid : datetime.datetime
        The midpoint of the time bin (UTC).
    n_stamps : int
        The number of stamps combined into this stack.

    Attributes
    ----------
    flux : enmap.ndmap
        The stacked flux stamp.
    ivar : enmap.ndmap
        The inverse variance of the stacked flux stamp.
    t_start : datetime.datetime
        The start edge of the time bin (UTC).
    t_end : datetime.datetime
        The end edge of the time bin (UTC).
    t_mid : datetime.datetime
        The midpoint of the time bin (UTC).
    n_stamps : int
        The number of stamps combined into this stack.
    """

    def __init__(
        self,
        flux: enmap.ndmap,
        ivar: enmap.ndmap,
        t_start: datetime.datetime,
        t_end: datetime.datetime,
        t_mid: datetime.datetime,
        n_stamps: int,
    ):
        self.flux = flux
        self.ivar = ivar
        self.t_start = t_start
        self.t_end = t_end
        self.t_mid = t_mid
        self.n_stamps = n_stamps


def clean_stamps(stamps: Stamps, log: FilteringBoundLogger | None = None) -> Stamps:
    """
    Remove unusable stamps.

    A stamp is removed if its time is not finite, or if any pixel of its
    flux or ivar stamp is non-finite, or if any ivar pixel is not positive.

    Parameters
    ----------
    stamps : Stamps
        The stamps to clean.
    log : FilteringBoundLogger | None, optional
        Logger to use. If None, a default logger is used.

    Returns
    -------
    stamps : Stamps
        A new Stamps object containing only the usable stamps.
    """
    log = (log or structlog.get_logger()).bind(func="clean_stamps")
    n_bad_time = 0
    n_bad_pixels = 0
    cleaned_flux_stamps = []
    cleaned_ivar_stamps = []
    cleaned_times = []

    for flux_stamp, ivar_stamp, time in zip(
        stamps.flux_stamps, stamps.ivar_stamps, stamps.times
    ):
        if not isinstance(time, datetime.datetime):
            n_bad_time += 1
            continue
        if not (
            np.all(np.isfinite(flux_stamp))
            and np.all(np.isfinite(ivar_stamp))
            and np.all(ivar_stamp > 0)
        ):
            n_bad_pixels += 1
            continue

        cleaned_flux_stamps.append(flux_stamp)
        cleaned_ivar_stamps.append(ivar_stamp)
        cleaned_times.append(time)

    n_input = len(stamps.flux_stamps)
    n_kept = len(cleaned_flux_stamps)

    log.debug(
        "clean_stamps.summary",
        n_input=n_input,
        n_kept=n_kept,
        n_bad_time=n_bad_time,
        n_bad_pixels=n_bad_pixels,
    )

    if n_kept == 0 and n_input > 0:
        log.warning("clean_stamps.no_usable_stamps", n_input=n_input)
    return Stamps(
        flux_stamps=cleaned_flux_stamps,
        ivar_stamps=cleaned_ivar_stamps,
        times=cleaned_times,
    )


class StackingMethod(ABC):
    """
    Abstract base class for stacking methods.

    Subclasses implement ``combine``, which defines how a set of stamps is
    combined into a single stamp. ``stack`` handles cleaning, time binning,
    and construction of the StackedStamp objects, and should generally not
    be overridden.
    """

    @abstractmethod
    def combine(
        self, flux: np.ndarray, ivar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Combine a set of stamps into a single stamp.

        Parameters
        ----------
        flux : np.ndarray
            Flux stamps, shape (N, ny, nx).
        ivar : np.ndarray
            Inverse variance stamps, shape (N, ny, nx).

        Returns
        -------
        flux : np.ndarray
            The combined flux stamp, shape (ny, nx).
        ivar : np.ndarray
            The inverse variance of the combined flux stamp, shape (ny, nx).
        """

    def stack(
        self, stamps: Stamps, bins: TimeBinning, log: FilteringBoundLogger | None = None
    ) -> list[StackedStamp]:
        """
        Stack a single source's stamps in time bins, producing a stacked light curve.

        The stamps are cleaned with ``clean_stamps``, assigned to bins, and the
        stamps in each bin are combined with ``combine``. Stamps outside the
        bin range are dropped. Bins with no usable stamps are filled with a
        StackedStamp with NaN flux, zero ivar, and ``n_stamps == 0``.

        Parameters
        ----------
        stamps : Stamps
            The stamps for a single source.
        bins : TimeBinning
            The time binning to stack in.
        log : FilteringBoundLogger | None, optional
            Logger to use. If None, a default logger is used.

        Returns
        -------
        stacks : list[StackedStamp]
            One StackedStamp per time bin, in time order. Empty if ``stamps``
            contains no stamps.
        """
        log = (log or structlog.get_logger()).bind(method=type(self).__name__)
        if not stamps.flux_stamps:
            log.warning("StackingMethod.stack.no_stamps", n_stamps=0)
            return []
        wcs = stamps.flux_stamps[0].wcs
        template = stamps.flux_stamps[0]
        stamps = clean_stamps(stamps=stamps, log=log)
        edges = bins.edges()
        indices = np.digitize([t.timestamp() for t in stamps.times], edges)
        stacks = []
        for i in range(1, len(edges)):
            t_start = datetime.datetime.fromtimestamp(edges[i - 1], tz=datetime.UTC)
            t_end = datetime.datetime.fromtimestamp(edges[i], tz=datetime.UTC)
            t_mid = datetime.datetime.fromtimestamp(
                (edges[i - 1] + edges[i]) / 2, tz=datetime.UTC
            )
            if not np.any(indices == i):
                log.debug(
                    "StackingMethod.stack.no_stamps_in_bin",
                    bin_start=t_start,
                    bin_end=t_end,
                )
                stacks.append(
                    StackedStamp(
                        flux=enmap.enmap(np.full_like(template, np.nan), wcs),
                        ivar=enmap.enmap(
                            np.zeros_like(template), wcs, dtype=np.float64
                        ),
                        t_start=t_start,
                        t_end=t_end,
                        t_mid=t_mid,
                        n_stamps=0,
                    )
                )
                continue
            cur_stamps = stamps.get_items(
                [j for j, idx in enumerate(indices) if idx == i]
            )
            flux = np.stack(cur_stamps.flux_stamps)
            ivar = np.stack(cur_stamps.ivar_stamps)
            f, w = self.combine(flux, ivar)
            stacks.append(
                StackedStamp(
                    flux=enmap.enmap(f, wcs),
                    ivar=enmap.enmap(w, wcs),
                    t_start=t_start,
                    t_end=t_end,
                    t_mid=t_mid,
                    n_stamps=len(cur_stamps.flux_stamps),
                )
            )
        log.debug("StackingMethod.stack.stacked", n_stamps=len(stamps.flux_stamps))
        return stacks


class MeanStacking(StackingMethod):
    """
    Unweighted mean stacking.

    The flux is the simple mean of the stamps, and the ivar is the inverse of
    the variance of that mean, ``N**2 / sum(1 / ivar)``.
    """

    def combine(
        self, flux: np.ndarray, ivar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Combine stamps with an unweighted mean.

        Parameters
        ----------
        flux : np.ndarray
            Flux stamps, shape (N, ny, nx).
        ivar : np.ndarray
            Inverse variance stamps, shape (N, ny, nx).

        Returns
        -------
        mean_flux : np.ndarray
            The mean flux stamp, shape (ny, nx).
        mean_ivar : np.ndarray
            The inverse variance of the mean flux stamp, shape (ny, nx).
        """
        mean_flux = np.mean(flux, axis=0)
        mean_ivar = len(ivar) ** 2 / np.sum(1 / ivar, axis=0)
        return mean_flux, mean_ivar


class InverseVarianceStacking(StackingMethod):
    """
    Inverse variance weighted mean stacking.

    The flux is ``sum(flux * ivar) / sum(ivar)`` and the ivar is ``sum(ivar)``.
    """

    def combine(
        self, flux: np.ndarray, ivar: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Combine stamps with an inverse variance weighted mean.

        Parameters
        ----------
        flux : np.ndarray
            Flux stamps, shape (N, ny, nx).
        ivar : np.ndarray
            Inverse variance stamps, shape (N, ny, nx).

        Returns
        -------
        weighted_mean_flux : np.ndarray
            The weighted mean flux stamp, shape (ny, nx).
        weighted_mean_ivar : np.ndarray
            The inverse variance of the weighted mean flux stamp, shape (ny, nx).
        """
        weighted_mean_flux = np.sum(flux * ivar, axis=0) / np.sum(ivar, axis=0)
        weighted_mean_ivar = np.sum(ivar, axis=0)
        return weighted_mean_flux, weighted_mean_ivar


class Stacker:
    """
    Create flux and ivar stamps for a list of sources from a set of maps, and
    stack them in time bins.

    Stamps are cached after ``stamp`` is called, so repeated calls to ``stack``
    with the same sources and thumbnail width (e.g. with different binnings or
    stacking methods) do not re-read the maps.

    Parameters
    ----------
    reader : MapCatDatabaseReader
        Reader used to get the list of maps from the database.
    preprocessors : list[MapPreprocessor] | None, optional
        Preprocessors applied to each map after reading and before stamping.
    log : FilteringBoundLogger | None, optional
        Logger to use. If None, a default logger is used.

    Attributes
    ----------
    reader : MapCatDatabaseReader
        Reader used to get the list of maps from the database.
    preprocessors : list[MapPreprocessor]
        Preprocessors applied to each map after reading and before stamping.
    maps : list[ProcessableMap]
        Maps returned by the reader, built lazily when stamping.
    stamps : list[Stamps] | None
        Stamps from the most recent call to ``stamp``, one per source, or None
        if ``stamp`` has not been called.
    log : FilteringBoundLogger
        Logger.
    """

    def __init__(
        self,
        reader: MapCatDatabaseReader,  # TODO: Support readers other than MapCatDatabaseReader
        preprocessors: list[MapPreprocessor] | None = None,
        log: FilteringBoundLogger | None = None,
    ):
        self.reader = reader
        self.preprocessors = preprocessors or []
        self.maps = self.reader.map_list()

        self.stamps: list[Stamps] | None = None  # Will be set by the stamp() method
        self._stamped_sources: list[RegisteredSource] | None = (
            None  # Will be set by the stamp() method
        )
        self._stamped_thumb_width: u.Quantity | None = (
            None  # Will be set by the stamp() method
        )

        self.log = log or structlog.get_logger()

    def _read_map(self, imap: ProcessableMap) -> ProcessableMap:
        """
        Build a map, apply the preprocessors, and finalize it for stamping.

        Parameters
        ----------
        imap : ProcessableMap
            The map to read.

        Returns
        -------
        imap : ProcessableMap
            The finalized map. May be a different type from the input if a
            preprocessor changes the map type.
        """
        imap.build()

        if self.preprocessors:
            # Note preprocessors can change the type of the map, so we need to check the type after preprocessing
            for preprocessor in self.preprocessors:
                imap = preprocessor.preprocess(imap)

        imap.finalize()

        return imap

    def stamp(
        self, sources: list[RegisteredSource], thumb_width: u.Quantity = 20 * u.arcmin
    ) -> list[Stamps]:
        """
        Cut flux and ivar stamps around each source from every map.

        Each map is read once and released after all sources have been
        stamped. The ivar stamp is computed as ``(snr / flux)**2``, and the
        time is the value of the map's ``time_mean`` at the source position.
        The time is NaN if it is not finite or not more than zero, for
        example if the map does not cover the source. ``clean_stamps``
        removes these stamps. The result is cached on the Stacker.

        Parameters
        ----------
        sources : list[RegisteredSource]
            The sources to stamp.
        thumb_width : u.Quantity, optional
            Radius of the stamps. Default is 20 arcmin.

        Returns
        -------
        stamps : list[Stamps]
            One Stamps object per source, in the same order as ``sources``.

        Raises
        ------
        ValueError
            If any map has no time map.
        """
        log = self.log.bind(func="Stacker.stamp")
        log.info(
            "Stacker.stamp.start",
            n_sources=len(sources),
            n_maps=len(self.maps),
            thumb_width=thumb_width,
        )
        stamps = np.empty((len(sources), 3, len(self.maps)), dtype=object)
        for j, raw_map in enumerate(self.maps):
            cur_map = self._read_map(raw_map)
            if cur_map.time_mean is None:
                log.error(
                    "Stacker.stamp.missing_time_map",
                    map_index=j,
                    map_type=type(cur_map).__name__,
                )
                raise ValueError(
                    f"Map {j} ({type(cur_map).__name__}) has no time map "
                    "(time_mean is None). Stacking needs a time map to assign "
                    "stamps to time bins."
                )
            for i, source in enumerate(sources):
                fstamp = reproject.thumbnails(
                    cur_map.flux,
                    [
                        source.dec.to(u.rad).value,
                        source.ra.to(u.rad).value,
                    ],
                    r=thumb_width.to(u.rad).value,
                )
                snrstamp = reproject.thumbnails(
                    cur_map.snr,
                    [
                        source.dec.to(u.rad).value,
                        source.ra.to(u.rad).value,
                    ],
                    r=thumb_width.to(u.rad).value,
                )
                tstamp = reproject.thumbnails(
                    cur_map.time_mean,
                    [
                        source.dec.to(u.rad).value,
                        source.ra.to(u.rad).value,
                    ],
                    r=thumb_width.to(u.rad).value,
                )
                time = float(tstamp.at([0, 0]))
                # A time map is 0 where the map has no data. A time of 0 is
                # thus a missing time, as in ProcessableMap.get_pixel_times.
                if np.isfinite(time) and time > 0:
                    time = datetime.datetime.fromtimestamp(time, tz=datetime.UTC)
                else:
                    time = np.nan

                stamps[i, 0, j] = fstamp
                stamps[i, 1, j] = (snrstamp / fstamp) ** 2
                stamps[i, 2, j] = time

            log.debug("Stacker.stamp.map_done", map_index=j)
            cur_map.release()
            raw_map.release()

        stamps_list = []

        for i in range(len(stamps)):
            cur_stamps = stamps[i, 0, :].tolist()
            cur_ivar_stamps = stamps[i, 1, :].tolist()
            cur_times = stamps[i, 2, :].tolist()
            stamp = Stamps(
                flux_stamps=cur_stamps, ivar_stamps=cur_ivar_stamps, times=cur_times
            )
            stamps_list.append(stamp)

        self.stamps = stamps_list
        self._stamped_sources = list(sources)
        self._stamped_thumb_width = thumb_width
        log.info("Stacker.stamp.completed")

        return stamps_list

    def stack(
        self,
        sources: list[RegisteredSource],
        method: StackingMethod,
        bins: TimeBinning,
        thumb_width: u.Quantity = 20 * u.arcmin,
    ) -> list[list[StackedStamp]]:
        """
        Stack each source's stamps in time bins, producing a stacked light curve per source.

        Uses cached stamps if ``stamp`` was last called with the same sources
        and thumbnail width; otherwise the maps are re-stamped.

        Parameters
        ----------
        sources : list[RegisteredSource]
            The sources to stack.
        method : StackingMethod
            The method used to combine the stamps in each bin.
        bins : TimeBinning
            The time binning to stack in.
        thumb_width : u.Quantity, optional
            Radius of the stamps. Default is 20 arcmin.

        Returns
        -------
        stacks : list[list[StackedStamp]]
            One list per source, in the same order as ``sources``. Each inner
            list is that source's stacked light curve, with one StackedStamp
            per time bin.

        Raises
        ------
        ValueError
            If the maps have to be stamped and any map has no time map.
        """
        log = self.log.bind(func="Stacker.stack", method=type(method).__name__)
        cached = (
            self.stamps is not None
            and self._stamped_sources == sources
            and self._stamped_thumb_width == thumb_width
        )
        log.debug(
            "Stacker.stack.using_cached_stamps"
            if cached
            else "Stacker.stack.restamping"
        )
        stamps: list[Stamps] = (
            self.stamps if cached else self.stamp(sources, thumb_width)
        )

        return [
            method.stack(s, bins, log=log.bind(source_id=src.source_id))
            for src, s in zip(sources, stamps)
        ]


class StackedStampMap(ProcessableMap):
    """
    A ProcessableMap that contains one StackedStamp.

    Use this class to give a StackedStamp to code that needs a ProcessableMap,
    for example ``gaussian_fit``. The map is ready when you create it:
    ``build`` and ``finalize`` do no work.

    The SNR map is ``flux * sqrt(ivar)``, thus the noise map (``flux / snr``)
    is ``1 / sqrt(ivar)``. Each pixel of the time maps has the time of the
    bin: ``time_first`` is ``t_start``, ``time_mean`` is ``t_mid`` and
    ``time_last`` is ``t_end``.

    The stamps from ``Stacker.stamp`` come from ``pixell.reproject.thumbnails``.
    Thus the WCS of the stamp puts the source at RA = Dec = 0, not at the
    position of the source on the sky. ``force_stacks`` uses this.

    ``release`` removes the arrays from memory, and ``build`` cannot read them
    again. Thus, do not call ``release`` on this map if you must use it again.

    Parameters
    ----------
    stacked_stamp : StackedStamp
        The stacked stamp to contain.
    frequency : str
        The frequency band of the maps in the stack, for example ``"f090"``.
    array : str
        The array of the maps in the stack, for example ``"pa5"``.
    instrument : str, optional
        The instrument of the maps in the stack. Default is ``"SOLAT"``.
    flux_units : u.Unit, optional
        The unit of the flux stamp. Default is ``u.Jy``.

    Attributes
    ----------
    stacked_stamp : StackedStamp
        The stacked stamp.
    flux : enmap.ndmap
        The stacked flux stamp.
    snr : enmap.ndmap
        The SNR of the stacked flux stamp, ``flux * sqrt(ivar)``.
    weights : enmap.ndmap
        The inverse variance of the stacked flux stamp.
    map_resolution : u.Quantity
        The pixel size of the stamp. The stamps from ``Stacker.stamp`` have
        half the pixel size of the input maps.
    """

    def __init__(
        self,
        stacked_stamp: StackedStamp,
        frequency: str,
        array: str,
        instrument: str = "SOLAT",
        flux_units: u.Unit = u.Jy,
    ):
        self.stacked_stamp = stacked_stamp
        self.flux = stacked_stamp.flux
        self.weights = stacked_stamp.ivar
        self.snr = np.sqrt(stacked_stamp.ivar) * stacked_stamp.flux

        # Unix times are approximately 1.7e9 s. float32 keeps only 7 digits,
        # thus the time maps must be float64 also when the stamps are float32.
        wcs = stacked_stamp.flux.wcs
        shape = stacked_stamp.flux.shape
        self.time_first = enmap.full(
            shape, wcs, stacked_stamp.t_start.timestamp(), dtype=np.float64
        )
        self.time_mean = enmap.full(
            shape, wcs, stacked_stamp.t_mid.timestamp(), dtype=np.float64
        )
        self.time_last = enmap.full(
            shape, wcs, stacked_stamp.t_end.timestamp(), dtype=np.float64
        )

        self.observation_start = Time(stacked_stamp.t_start, scale="utc")
        self.observation_end = Time(stacked_stamp.t_end, scale="utc")
        self.observation_time = Time(stacked_stamp.t_mid, scale="utc")
        self.observation_length = self.observation_end - self.observation_start

        self.frequency = frequency
        self.array = array
        self.instrument = instrument
        self.flux_units = flux_units
        self.map_resolution = u.Quantity(
            abs(wcs.wcs.cdelt[0]), wcs.wcs.cunit[0] or u.deg
        )

        self._hits = None
        self.finalized = True

    def build(self):
        """
        Do nothing. The map is complete when you create it.
        """

    def finalize(self):
        """
        Set ``finalized`` to True. The map is complete when you create it.
        """
        self.finalized = True

    def _compute_hits(self) -> enmap.ndmap:
        """
        Return the pixels that have data in the stack.

        A stack has no hits map. A pixel has data if its flux is finite and
        its ivar is more than zero.

        Returns
        -------
        hits : enmap.ndmap
            1 for a pixel with data, 0 for a pixel without data.
        """
        return (np.isfinite(self.flux) & (self.weights > 0)).astype(np.int32)

    def _compute_valid_pixel_mask(self) -> enmap.ndmap:
        """
        Return the valid pixels. This is the same as the hits map.

        Returns
        -------
        mask : enmap.ndmap
            1 for a valid pixel, 0 for a pixel that is not valid.
        """
        return self._compute_hits()


def stamp_half_width(stamp: enmap.ndmap) -> u.Quantity:
    """
    Return the largest thumbnail half-width that ``gaussian_fit`` accepts on a stamp.

    The source is at the center pixel of the stamp.

    Parameters
    ----------
    stamp : enmap.ndmap
        The stamp.

    Returns
    -------
    half_width : u.Quantity
        The number of pixels from the center pixel to the nearest edge,
        multiplied by the pixel size.
    """
    res = u.Quantity(abs(stamp.wcs.wcs.cdelt[0]), stamp.wcs.wcs.cunit[0] or u.deg)
    return ((min(stamp.shape[-2:]) - 1) // 2) * res


def force_stacks(
    stacks: list[list[StackedStamp]],
    sources: list[RegisteredSource],
    frequency: str,
    array: str,
    fwhm: u.Quantity | None = None,
    instrument: str = "SOLAT",
    flux_units: u.Unit = u.Jy,
    thumbnail_half_width: u.Quantity = 10 * u.arcmin,
    fit_centroid: bool = False,
    log: FilteringBoundLogger | None = None,
    **gaussian_fit_kwargs,
) -> list[list[MeasuredSource]]:
    """
    Measure the flux of each source in each stacked stamp with ``gaussian_fit``.

    The function fits each stacked stamp separately. The WCS of a stamp
    from ``Stacker.stamp`` puts the source at RA = Dec = 0. Thus the
    function fits a copy of the source at RA = Dec = 0, and then puts the
    catalog RA and Dec on the result. ``offset_ra`` and ``offset_dec`` of
    the result are offsets on the sky from the catalog position.

    A bin with no stamps (``n_stamps == 0``) has NaN flux. Its result has
    the ``forced.bad_thumbnail`` flag, thus ``fit_failed`` is True. Every
    source gets one result for each bin, thus the results stay aligned
    with the time bins.

    The observation times of each result are the times of its bin.

    Parameters
    ----------
    stacks : list[list[StackedStamp]]
        The output of ``Stacker.stack``: one list for each source, with one
        StackedStamp for each time bin.
    sources : list[RegisteredSource]
        The sources, in the same sequence as ``stacks``. The function does
        not change them.
    frequency : str
        The frequency band of the maps in the stack, for example ``"f090"``.
    array : str
        The array of the maps in the stack, for example ``"pa5"``.
    fwhm : u.Quantity | None, optional
        The FWHM of the beam. If None, ``gaussian_fit`` gets the FWHM from
        ``frequency``, ``array`` and ``instrument``. Give a value if the
        stack contains maps of more than one array. Default is None.
    instrument : str, optional
        The instrument of the maps in the stack. Default is ``"SOLAT"``.
    flux_units : u.Unit, optional
        The unit of the flux stamps. This is the flux unit of the maps that
        the Stacker read. Default is ``u.Jy``.
    thumbnail_half_width : u.Quantity, optional
        The half-width of the thumbnail that ``gaussian_fit`` cuts from each
        stamp. It must not be more than the half-width of the stamps. Default
        is 10 arcmin.
    fit_centroid : bool, optional
        If True, fit the position and the shape of the source. If False, fit
        only the amplitude at the source position, with the beam shape.
        Default is False.
    log : FilteringBoundLogger | None, optional
        Logger to use. If None, a default logger is used.
    **gaussian_fit_kwargs
        Other keyword arguments for ``gaussian_fit``, for example
        ``allowable_center_offset`` or ``goodness_of_fit_threshold``. Do not
        give ``reproject_thumb`` or ``pointing_model``: the stamps are already
        reprojected, and the Stacker already used the map positions.

    Returns
    -------
    measured : list[list[MeasuredSource]]
        One list for each source, in the same sequence as ``sources``. Each
        list has one MeasuredSource for each StackedStamp, in time order.

    Raises
    ------
    ValueError
        If ``stacks`` and ``sources`` do not have the same length, if
        ``gaussian_fit_kwargs`` contains ``reproject_thumb`` or
        ``pointing_model``, or if ``thumbnail_half_width`` is more than
        the half-width of the stamps.
    """
    log = (log or structlog.get_logger()).bind(func="force_stacks")

    if len(stacks) != len(sources):
        raise ValueError(
            f"stacks has {len(stacks)} entries, but sources has {len(sources)}"
        )
    for key in ("reproject_thumb", "pointing_model"):
        if key in gaussian_fit_kwargs:
            raise ValueError(f"force_stacks does not accept {key}")

    # All stamps of a Stacker have the same geometry, thus one check is
    # sufficient.
    first = next((s for source_stacks in stacks for s in source_stacks), None)
    if first is not None:
        max_half_width = stamp_half_width(first.flux)
        if thumbnail_half_width > max_half_width:
            raise ValueError(
                f"thumbnail_half_width ({thumbnail_half_width}) is more than the "
                f"half-width of the stamps ({max_half_width.to(u.arcmin)}). "
                "Use a smaller thumbnail_half_width, or a larger Stacker thumb_width."
            )

    log.info(
        "force_stacks.start",
        n_sources=len(sources),
        n_bins=len(stacks[0]) if stacks else 0,
        thumbnail_half_width=thumbnail_half_width,
        fit_centroid=fit_centroid,
    )

    measured_sources = []
    for source, source_stacks in zip(sources, stacks):
        # gaussian_fit changes the RA and Dec of the source that it gets, and
        # the stamp has the source at RA = Dec = 0. Thus fit a copy.
        centered = source.model_copy(update={"ra": 0.0 * u.deg, "dec": 0.0 * u.deg})
        source_measured = []
        for stacked_stamp in source_stacks:
            if stacked_stamp.n_stamps == 0:
                log.debug(
                    "force_stacks.no_stamps_in_bin",
                    source_id=source.source_id,
                    bin_start=stacked_stamp.t_start,
                    bin_end=stacked_stamp.t_end,
                )
            stacked_map = StackedStampMap(
                stacked_stamp=stacked_stamp,
                frequency=frequency,
                array=array,
                instrument=instrument,
                flux_units=flux_units,
            )
            (measured,) = gaussian_fit(
                input_map=stacked_map,
                source_list=[centered.model_copy()],
                fit_centroid=fit_centroid,
                thumbnail_half_width=thumbnail_half_width,
                fwhm=fwhm,
                reproject_thumb=False,
                log=log,
                **gaussian_fit_kwargs,
            )

            measured.ra, measured.dec = source.ra, source.dec
            if measured.crossmatches:
                measured.crossmatches[0].ra = source.ra
                measured.crossmatches[0].dec = source.dec
            measured.observation_start_time = stacked_map.observation_start
            measured.observation_mean_time = stacked_map.observation_time
            measured.observation_end_time = stacked_map.observation_end
            source_measured.append(measured)
        measured_sources.append(source_measured)

    log.info(
        "force_stacks.completed",
        n_measured=sum(len(m) for m in measured_sources),
        n_failed=sum(m.fit_failed for ms in measured_sources for m in ms),
    )
    return measured_sources
