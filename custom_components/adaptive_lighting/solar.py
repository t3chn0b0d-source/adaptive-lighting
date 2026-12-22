"""Outdoor light curve for the `solar` brightness and color temperature modes.

The curve follows how bright it looks outside, calculated from the sun's elevation
at the observer's location. It needs no sunrise or sunset events, so it also works
where the sun does not rise or set.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

import astral.sun

if TYPE_CHECKING:
    from collections.abc import Callable

# Civil dusk and dawn. The curve is at its minimum at and below this elevation.
DARK_ELEVATION = -6.0
# On days when the noon sun stays below this elevation, the peak is lower.
MIN_PEAK_ELEVATION = 10.0
# The last part of the fade, next to the minimum, is rounded to stop gradually.
ROUNDED_FRACTION = 0.2

_HALF_DAY = timedelta(hours=12)


def log_illuminance(elevation: float) -> float:
    """Return the base-10 logarithm of the relative clear-sky illuminance.

    The formula is from P. M. Janiczek and J. A. DeYoung, "Computer Programs for Sun
    and Moon Illuminance", US Naval Observatory Circular 171 (1987). The eye adapts to
    changing light, so perceived brightness follows the logarithm of the illuminance.
    """
    altitude = math.radians(elevation)
    # Ratio of the Earth's radius to the height of a uniform atmosphere.
    radius = 753.66156
    refracted = math.asin(radius * math.cos(altitude) / (radius + 1))
    air_mass = radius * (math.cos(refracted) - math.sin(altitude)) + math.cos(refracted)
    direct = math.exp(-0.21 * air_mass) * math.sin(altitude)
    diffuse = 0.0289 * math.exp(-0.042 * air_mass)
    return math.log10(
        direct + diffuse * (1 + math.radians(elevation + 90) * math.sin(altitude)),
    )


def round_dark_end(progress: float) -> float:
    """Ease the curve near its minimum without changing where it starts or ends."""
    if progress >= ROUNDED_FRACTION:
        return progress
    return progress**2 * (2 * ROUNDED_FRACTION - progress) / ROUNDED_FRACTION**2


@dataclass(frozen=True)
class SolarCurve:
    """Follow the outdoor light, from 0 (dark) to 1 (peak).

    `peak_flatness` is a percentage. It lowers the elevation at which the peak starts,
    from the noon elevation (0) to the horizon (100).
    """

    observer: astral.Observer
    peak_flatness: float = 0

    def _elevation(self, dt: datetime.datetime) -> float:
        return astral.sun.elevation(self.observer, dt, with_refraction=False)

    def _nearest_noon(self, dt: datetime.datetime) -> datetime.datetime:
        """Return the solar noon closest to `dt`."""
        # The date of a solar noon in UTC can differ from the date of `dt`.
        noons = (
            astral.sun.noon(self.observer, dt.date() + timedelta(days=days))
            for days in (-1, 0, 1)
        )
        return min(noons, key=lambda noon: abs(noon - dt))

    def _peak_elevation(self, noon: datetime.datetime) -> float:
        """Return the elevation at and above which the curve is at its peak."""
        highest = max(self._elevation(noon), MIN_PEAK_ELEVATION)
        return highest * (1 - self.peak_flatness / 100)

    def progress(self, dt: datetime.datetime) -> float:
        """Return the position on the curve at `dt`, between 0 and 1."""
        elevation = self._elevation(dt)
        if elevation <= DARK_ELEVATION:
            return 0.0
        peak = self._peak_elevation(self._nearest_noon(dt))
        if elevation >= peak:
            return 1.0
        dark = log_illuminance(DARK_ELEVATION)
        fraction = (log_illuminance(elevation) - dark) / (log_illuminance(peak) - dark)
        return round_dark_end(min(fraction, 1.0))

    def night_fraction(self, dt: datetime.datetime) -> float | None:
        """Return the distance to solar midnight on a dark night, squared.

        The value is 1 at dusk and dawn and 0 at solar midnight. It is None when
        it is not dark.
        """
        if self._elevation(dt) > DARK_ELEVATION:
            return None
        noon = self._nearest_noon(dt)
        midnight = noon + _HALF_DAY if dt >= noon else noon - _HALF_DAY
        if self._elevation(noon) <= DARK_ELEVATION:
            # Polar night: there is no dusk or dawn to start from.
            horizon = noon
        else:
            horizon = _find_crossing(
                lambda when: self._elevation(when) > DARK_ELEVATION,
                noon,
                midnight,
            )
        return min(1.0, (dt - midnight) / (horizon - midnight)) ** 2


def _find_crossing(
    condition: Callable[[datetime.datetime], bool],
    inside: datetime.datetime,
    outside: datetime.datetime,
) -> datetime.datetime:
    """Return when `condition` changes, to within a second.

    It must hold at `inside`, not at `outside`, and change once between them.
    """
    while abs(outside - inside) > timedelta(seconds=1):
        middle = inside + (outside - inside) / 2
        if condition(middle):
            inside = middle
        else:
            outside = middle
    return inside
