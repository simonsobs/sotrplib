"""
Generators for simulated sources. sim_sources.py contains the definitions
for the different types of sources, and these are the classes that implement
the random generation of those sources.
"""

import random
from abc import ABC, abstractmethod

import numpy as np
import uuid7 as uuid
from astropy import units as u
from astropy.coordinates import Angle, SkyCoord
from astropy.time import Time, TimeDelta
from socat.client.settings import SOCatClientSettings
from structlog import get_logger
from structlog.types import FilteringBoundLogger

from sotrplib.maps.core import ProcessableMap
from sotrplib.sims.sim_utils import (
    generate_random_positions,
    generate_random_positions_in_map,
)
from sotrplib.source_catalog.core import (
    CrossMatch,
    RegisteredSource,
    RegisteredSourceCatalog,
    SourceCatalog,
)

from .sim_sources import (
    FixedSimulatedSource,
    GaussianTransientSimulatedSource,
    SimulatedSource,
)


def random_datetime(start: Time, end: Time) -> Time:
    """Generate a random Time between `start` and `end`"""
    int_delta = int((end - start).to_value("s"))
    random_second = random.randrange(int_delta)
    return start + TimeDelta(random_second, format="sec")


def random_timedelta(min_td: TimeDelta, max_td: TimeDelta) -> TimeDelta:
    """Generate a random TimeDelta between `min_td` and `max_td`"""
    int_delta = int((max_td - min_td).to_value("s"))
    random_second = random.randrange(int_delta)
    return min_td + TimeDelta(random_second, format="sec")


class SimulatedSourceGenerator(ABC):
    @abstractmethod
    def generate(
        self,
        input_map: ProcessableMap | None = None,
        sky_box: tuple[SkyCoord, SkyCoord] | None = None,
        time_range: tuple[Time | None, Time | None] | None = None,
    ) -> tuple[list[SimulatedSource], SourceCatalog]:
        """
        Generate the simulated sources, optionally within a map or a sky_box on the sky.
        If input_map is provided, sky_box is to be ignored and inject only within the map area.
        If time_range is provided, it specifies the time range for the simulation.
        Returns both the list of the core 'sources' for use in the source
        simulator, as well as a source catlaog that contains at least some of
        the sources (some may be hidden for testing blind searches)
        """
        return


class FixedSourceGenerator(SimulatedSourceGenerator):
    """
    In-place source generator using photutils.
    """

    def __init__(
        self,
        min_flux: u.Quantity,
        max_flux: u.Quantity,
        number: int,
        catalog_fraction: float = 1.0,
        edge_pad: u.Quantity = 0.0 * u.arcmin,
        log: FilteringBoundLogger | None = None,
    ):
        self.min_flux = min_flux.to(u.Jy)
        self.max_flux = max_flux.to(u.Jy)
        self.number = number
        self.catalog_fraction = catalog_fraction
        self.edge_pad = edge_pad.to(u.deg)
        self.log = log or get_logger()

    def _pad_sky_box(
        self, ra_lims: tuple[Angle, Angle], dec_lims: tuple[Angle, Angle]
    ) -> tuple[tuple[Angle, Angle], tuple[Angle, Angle]]:
        """
        Remove edge_pad from each side of the box. The RA pad is
        edge_pad / cos(|dec|) at the declination nearest a pole, so the pad
        on the sky is at least edge_pad. If the box covers all RA, do not pad
        in RA.
        """
        dec_lims = (dec_lims[0] + self.edge_pad, dec_lims[1] - self.edge_pad)
        if dec_lims[0] >= dec_lims[1]:
            raise ValueError(
                f"edge_pad={self.edge_pad} is too large for the declination range"
            )
        ra_width = Angle(ra_lims[1] - ra_lims[0]).wrap_at(360 * u.deg)
        if ra_width >= 359 * u.deg:
            return ra_lims, dec_lims
        max_abs_dec = max(abs(dec_lims[0]), abs(dec_lims[1]))
        ra_pad = self.edge_pad / np.cos(max_abs_dec.to_value(u.rad))
        if 2 * ra_pad >= ra_width:
            raise ValueError(f"edge_pad={self.edge_pad} is too large for the RA range")
        ra_lims = (
            Angle(ra_lims[0] + ra_pad).wrap_at(360 * u.deg),
            Angle(ra_lims[1] - ra_pad).wrap_at(360 * u.deg),
        )
        return ra_lims, dec_lims

    def generate(
        self,
        input_map: ProcessableMap | None = None,
        sky_box: tuple[SkyCoord, SkyCoord] | None = None,
        time_range: tuple[Time | None, Time | None] | None = None,
    ):
        if sky_box is None and input_map is None:
            sky_box = [
                SkyCoord(ra=0.0 * u.deg, dec=-89.99 * u.deg),
                SkyCoord(ra=359.99 * u.deg, dec=89.99 * u.deg),
            ]

        if input_map is not None:
            edge_pad_pixels = int(
                np.ceil((self.edge_pad / input_map.map_resolution).to_value(u.one))
            )
            positions = generate_random_positions_in_map(
                self.number, input_map.flux, edge_pad_pixels=edge_pad_pixels
            )
        else:
            # sky_box[0] = (ra_min, dec_min), sky_box[1] = (ra_max, dec_max).
            # When the box wraps RA=0, sky_box[0].ra > sky_box[1].ra (e.g. 357° vs 3°);
            # generate_random_positions handles that by converting to negative RA.
            ra_lims = (sky_box[0].ra, sky_box[1].ra)
            dec_lims = (sky_box[0].dec, sky_box[1].dec)
            if self.edge_pad > 0 * u.deg:
                ra_lims, dec_lims = self._pad_sky_box(ra_lims, dec_lims)
            positions = generate_random_positions(
                self.number,
                ra_lims=ra_lims,
                dec_lims=dec_lims,
            )

        log = self.log.bind(sky_box=sky_box)

        # Potential issue with this setup is that you've got overlapping sources..?
        # But that's something we should probably handle anyway...
        # Another issue is that we're not actually generating sources on the
        # sphere, but that is not critical.
        source_ids = [uuid.create() for _ in range(self.number)]
        sources = [
            RegisteredSource(
                ra=positions[i][1],
                dec=positions[i][0],
                frequency=90.0 * u.GHz,
                flux=random.uniform(
                    self.min_flux.to_value("Jy"), self.max_flux.to_value("Jy")
                )
                * u.Jy,
                source_id=source_ids[i],
                source_type="simulated",
                err_ra=0.0 * u.deg,
                err_dec=0.0 * u.deg,
                err_flux=0.0 * u.Jy,
                crossmatches=[
                    CrossMatch(
                        source_id=source_ids[i],
                        source_type="simulated_fixed",
                        catalog_name="simulated",
                        ra=positions[i][1],
                        dec=positions[i][0],
                        angular_separation=0.0 * u.deg,
                        catalog_idx=source_ids[i],
                    )
                ],
            )
            for i in range(self.number)
        ]

        log = log.bind(n_sources=len(sources))

        catalog = RegisteredSourceCatalog(
            sources=sources[: int(self.number * self.catalog_fraction)]
        )
        simulated_sources = [
            FixedSimulatedSource(position=SkyCoord(ra=x.ra, dec=x.dec), flux=x.flux)
            for x in sources
        ]

        log.info("source_generation.fixed.complete")

        return simulated_sources, catalog


class GaussianTransientSourceGenerator(SimulatedSourceGenerator):
    def __init__(
        self,
        flare_earliest_time: Time | None,
        flare_latest_time: Time | None,
        flare_width_shortest: TimeDelta,
        flare_width_longest: TimeDelta,
        peak_amplitude_minimum: u.Quantity,
        peak_amplitude_maximum: u.Quantity,
        number: int,
        catalog_fraction: float = 1.0,
        log: FilteringBoundLogger | None = None,
    ):
        self.flare_earliest_time = flare_earliest_time
        self.flare_latest_time = flare_latest_time
        self.flare_width_shortest = flare_width_shortest
        self.flare_width_longest = flare_width_longest
        self.peak_amplitude_minimum = peak_amplitude_minimum.to(u.Jy)
        self.peak_amplitude_maximum = peak_amplitude_maximum.to(u.Jy)
        self.number = number
        self.catalog_fraction = catalog_fraction
        self.log = log or get_logger()

    def generate(
        self,
        input_map: ProcessableMap | None = None,
        sky_box: tuple[SkyCoord, SkyCoord] | None = None,
        time_range: tuple[Time | None, Time | None] | None = None,
    ):
        if sky_box is None and input_map is None:
            sky_box = [
                SkyCoord(ra=0.0 * u.deg, dec=-89.99 * u.deg),
                SkyCoord(ra=359.99 * u.deg, dec=89.99 * u.deg),
            ]

        if input_map is not None:
            self.flare_earliest_time = (
                input_map.observation_start
                if self.flare_earliest_time is None
                else self.flare_earliest_time
            )
            self.flare_latest_time = (
                input_map.observation_end
                if self.flare_latest_time is None
                else self.flare_latest_time
            )

        else:
            self.flare_earliest_time = (
                time_range[0] if time_range is not None else self.flare_earliest_time
            )
            self.flare_latest_time = (
                time_range[1] if time_range is not None else self.flare_latest_time
            )

        if self.flare_earliest_time is None or self.flare_latest_time is None:
            log = self.log.error(
                "GaussianTransientSourceGenerator.generate.timerange_invalid",
                flare_earliest_time=self.flare_earliest_time,
                flare_latest_time=self.flare_latest_time,
            )
            raise ValueError(
                f"Invalid time range: flare_earliest_time={self.flare_earliest_time}, flare_latest_time={self.flare_latest_time}"
            )

        log = self.log.bind(
            n=self.number,
            sky_box=sky_box,
            time_range=[self.flare_earliest_time, self.flare_latest_time],
        )

        source_ids = [uuid.create() for _ in range(self.number)]

        def random_datetime(start: Time, end: Time) -> Time:
            """Generate a random Time between `start` and `end`"""
            int_delta = int((end - start).to_value("s"))
            random_second = random.randrange(int_delta)
            return start + TimeDelta(random_second, format="sec")

        def random_timedelta(min_td: TimeDelta, max_td: TimeDelta) -> TimeDelta:
            """Generate a random TimeDelta between `min_td` and `max_td`"""
            int_delta = int((max_td - min_td).to_value("s"))
            random_second = random.randrange(int_delta)
            return min_td + TimeDelta(random_second, format="sec")

        if input_map is not None:
            positions = generate_random_positions_in_map(self.number, input_map.flux)
        else:
            # sky_box[0] = (ra_min, dec_min), sky_box[1] = (ra_max, dec_max).
            # When the box wraps RA=0, sky_box[0].ra > sky_box[1].ra (e.g. 357° vs 3°);
            # generate_random_positions handles that by converting to negative RA.
            positions = generate_random_positions(
                self.number,
                ra_lims=(sky_box[0].ra, sky_box[1].ra),
                dec_lims=(sky_box[0].dec, sky_box[1].dec),
            )

        sources = [
            RegisteredSource(
                ra=positions[i][1],
                dec=positions[i][0],
                frequency=90.0 * u.GHz,
                flux=random.uniform(
                    self.peak_amplitude_minimum.to_value("Jy"),
                    self.peak_amplitude_maximum.to_value("Jy"),
                )
                * u.Jy,
                source_id=source_ids[i],
                source_type="simulated",
                err_ra=0.0 * u.deg,
                err_dec=0.0 * u.deg,
                err_flux=0.0 * u.Jy,
                crossmatches=[
                    CrossMatch(
                        source_id=source_ids[i],
                        catalog_name="simulated",
                        source_type="simulated_gaussian",
                        ra=positions[i][1],
                        dec=positions[i][0],
                        angular_separation=0.0 * u.deg,
                        catalog_idx=source_ids[i],
                    )
                ],
            )
            for i in range(len(positions))
        ]

        catalog = RegisteredSourceCatalog(
            sources=sources[: int(len(sources) * self.catalog_fraction)]
        )
        simulated_sources = [
            GaussianTransientSimulatedSource(
                position=SkyCoord(ra=x.ra, dec=x.dec),
                peak_time=random_datetime(
                    self.flare_earliest_time, self.flare_latest_time
                ),
                flare_width=random_timedelta(
                    self.flare_width_shortest, self.flare_width_longest
                ),
                peak_amplitude=x.flux,
            )
            for x in sources
        ]

        log = log.bind(
            n_simulated_sources=len(simulated_sources),
            injected_in="map" if input_map is not None else "box",
            earliest_flare=min(simulated_sources, key=lambda x: x.peak_time).peak_time,
            latest_flare=max(simulated_sources, key=lambda x: x.peak_time).peak_time,
        )

        log.info("source_simulation.gaussian.complete")

        return simulated_sources, catalog


class SOCatSourceGenerator(SimulatedSourceGenerator):
    """
    A source generator that uses an existing source catalog in SOCat format.
    We then generate simulated sources based on that catalog, so it can be
    matched against the same catalog.
    """

    def __init__(
        self,
        fraction_fixed: float,
        fraction_gaussian: float,
        flare_earliest_time: Time,
        flare_latest_time: Time,
        flare_width_shortest: TimeDelta,
        flare_width_longest: TimeDelta,
        peak_amplitude_minimum_factor: float,
        peak_amplitude_maximum_factor: float,
        log: FilteringBoundLogger | None = None,
    ):
        """
        Parameters
        ----------
        fraction_fixed: float
            Fraction of sources in the catalog to inject as 'fixed' flux sources.
        fraction_gaussian: float
            Fraction of sources to inject as gaussian flares.

        Notes
        -----
        The fraction of fixed and gaussian sources together must be less than 1.0.
        For information on the flare parameters, see the `GaussianTransientSourceGenerator` class.
        """

        if (fraction_fixed + fraction_gaussian) > 1.0:
            raise ValueError(
                "Incompatible fractions for fixed and gaussian sources in SOCat generation"
            )

        self.fraction_fixed = fraction_fixed
        self.fraction_gaussian = fraction_gaussian
        self.flare_earliest_time = flare_earliest_time
        self.flare_latest_time = flare_latest_time
        self.flare_width_shortest = flare_width_shortest
        self.flare_width_longest = flare_width_longest
        self.peak_amplitude_minimum_factor = peak_amplitude_minimum_factor
        self.peak_amplitude_maximum_factor = peak_amplitude_maximum_factor
        self.log = log or get_logger()

    def generate(
        self,
        input_map: ProcessableMap | None = None,
        sky_box: tuple[SkyCoord, SkyCoord] | None = None,
        time_range: tuple[Time | None, Time | None] | None = None,
    ):
        self.log = self.log.bind(
            func="sim_source_generator.SOCatSourceGenerator.generate"
        )
        socat_client_settings = SOCatClientSettings()
        socat_client = socat_client_settings.client

        if sky_box is None:
            sky_box = [
                SkyCoord(ra=0.0 * u.deg, dec=-89.99 * u.deg),
                SkyCoord(ra=359.99 * u.deg, dec=89.99 * u.deg),
            ]

        sources = socat_client.get_box_fixed(
            lower_left=sky_box[0], upper_right=sky_box[1]
        )
        random.shuffle(sources)

        number_of_sources = len(sources)

        number_of_fixed = int(number_of_sources * self.fraction_fixed)
        number_of_flares = int(number_of_sources * self.fraction_gaussian)
        self.log.info(
            "sim_source_generator.SOCatSourceGenerator.generate.loaded_catalog",
            n_sources=number_of_sources,
            n_fixed=number_of_fixed,
            n_flares=number_of_flares,
            sky_box=sky_box,
        )
        all_sources = [
            RegisteredSource(
                ra=source.position.ra,
                dec=source.position.dec,
                frequency=90.0 * u.GHz,
                flux=source.flux if source.flux is not None else u.Quantity(0.0, "Jy"),
                source_id=source.source_id,
                catalog_name="socat",
                source_type="simulated",
                err_ra=0.0 * u.deg,
                err_dec=0.0 * u.deg,
                err_flux=0.0 * u.Jy,
                crossmatches=[
                    CrossMatch(
                        ra=source.position.ra,
                        dec=source.position.dec,
                        source_id=source.source_id,
                        catalog_idx=source.source_id,
                        catalog_name="socat",
                        alternate_names=[source.name] if source.name else [],
                    )
                ],
            )
            for source in sources[: number_of_fixed + number_of_flares]
        ]

        fixed_sources = [
            FixedSimulatedSource(
                position=SkyCoord(ra=source.ra, dec=source.dec), flux=source.flux
            )
            for source in all_sources[:number_of_fixed]
        ]

        flare_sources = [
            GaussianTransientSimulatedSource(
                position=SkyCoord(ra=source.position.ra, dec=source.position.dec),
                peak_time=random_datetime(
                    self.flare_earliest_time, self.flare_latest_time
                ),
                flare_width=random_timedelta(
                    self.flare_width_shortest, self.flare_width_longest
                ),
                peak_amplitude=source.flux
                * random.uniform(
                    self.peak_amplitude_minimum_factor,
                    self.peak_amplitude_maximum_factor,
                ),
            )
            for source in sources[number_of_fixed : number_of_fixed + number_of_flares]
        ]

        catalog = RegisteredSourceCatalog(sources=all_sources)

        return fixed_sources + flare_sources, catalog
