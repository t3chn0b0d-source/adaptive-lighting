"""Outdoor light curve for the `solar` brightness and color temperature modes.

The curve follows how bright it looks outside, calculated from the sun's elevation
at the observer's location. It needs no sunrise or sunset events, so it also works
where the sun does not rise or set.

Optional boundaries limit when a fade starts or finishes. They are not a schedule: a
boundary acts only on days when the outdoor fade would fall outside it. The whole fade
then stretches or speeds up evenly, so the light never jumps.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field
from datetime import UTC, timedelta
from functools import cached_property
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

# A fade runs at most this many times faster than outdoors to respect a boundary. It
# starts earlier or finishes later instead, unless two boundaries leave less time.
MAX_FADE_SPEED = 2.0
# Shortest fade on nights that never get dark, and shortest time on each side of solar
# midnight for the blend to the sleep color.
MIN_DURATION = timedelta(hours=1)
# Morning boundaries closer than this make the light change quickly.
SHORT_MORNING = timedelta(minutes=90)
# A morning fade that starts this long before natural dawn may surprise people.
EARLY_MORNING = timedelta(hours=1)

_HALF_DAY = timedelta(hours=12)
_MIDNIGHT = datetime.time()
_NOON = datetime.time(12)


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
class Boundaries:
    """Local times that limit the fades. An evening time of 00:00 is the end of the day."""

    earliest_morning_fade_start: datetime.time | None = None
    latest_morning_fade_finish: datetime.time | None = None
    earliest_evening_fade_finish: datetime.time | None = None
    latest_evening_fade_finish: datetime.time | None = None

    @property
    def needs_darkness(self) -> bool:
        """Whether the light must reach the minimum, even if it stays light outside."""
        return (
            self.earliest_morning_fade_start is not None
            or self.latest_evening_fade_finish is not None
        )

    def problem(self) -> str | None:
        """Describe why these boundaries cannot be used, if so."""
        morning = self.earliest_morning_fade_start, self.latest_morning_fade_finish
        evening = self.earliest_evening_fade_finish, self.latest_evening_fade_finish
        if any(time is not None and time > _NOON for time in morning):
            return "morning fade times must be between 00:00 and 12:00"
        if any(time is not None and _MIDNIGHT < time < _NOON for time in evening):
            return "evening fade times must be between 12:00 and 00:00"
        start, finish = morning
        if start is not None and finish is not None and start >= finish:
            return "the earliest morning start must be before the latest finish"
        earliest, latest = evening
        # 00:00 is the end of the day, so it is later than any other time.
        if (
            earliest is not None
            and latest not in (None, _MIDNIGHT)
            and (earliest == _MIDNIGHT or earliest > latest)
        ):
            return "the earliest evening finish must not be after the latest finish"
        return None

    def has_short_morning(self) -> bool:
        """Whether the morning boundaries leave little time for the fade."""
        start, finish = (
            self.earliest_morning_fade_start,
            self.latest_morning_fade_finish,
        )
        if start is None or finish is None:
            return False
        day = datetime.date.min
        return (
            datetime.datetime.combine(day, finish)
            - datetime.datetime.combine(day, start)
        ) < SHORT_MORNING


@dataclass(frozen=True)
class _Fade:
    """A fade between dark and peak: when it happens outdoors, and indoors."""

    outdoor_dark: datetime.datetime
    outdoor_peak: datetime.datetime
    dark: datetime.datetime
    peak: datetime.datetime

    def position(self, dt: datetime.datetime) -> float:
        """Return how far the indoor fade is from dark (0) to peak (1)."""
        length = self.peak - self.dark
        if not length:
            return float(dt >= self.dark)
        return min(1.0, max(0.0, (dt - self.dark) / length))

    def outdoor_time(self, dt: datetime.datetime) -> datetime.datetime:
        """Return the time outdoors that the indoor light copies at `dt`."""
        length = self.outdoor_peak - self.outdoor_dark
        return self.outdoor_dark + self.position(dt) * length


@dataclass(frozen=True)
class _SolarDay:
    """The morning and evening fades around one solar noon."""

    noon: datetime.datetime
    peak_elevation: float
    # The sun stays too low all day.
    is_dark: bool
    # Whether the night before and the night after stay light outside.
    light_nights: tuple[bool, bool]
    morning: _Fade
    evening: _Fade


@dataclass(frozen=True)
class SolarCurve:
    """Follow the outdoor light, from 0 (dark) to 1 (peak).

    `peak_flatness` is a percentage. It lowers the elevation at which the peak starts,
    from the noon elevation (0) to the horizon (100).
    """

    observer: astral.Observer
    peak_flatness: float = 0
    boundaries: Boundaries = field(default_factory=Boundaries)
    timezone: datetime.tzinfo = UTC

    @cached_property
    def _days(self) -> dict[datetime.date, _SolarDay]:
        """Cache the calculated days."""
        return {}

    def _elevation(self, dt: datetime.datetime) -> float:
        return astral.sun.elevation(self.observer, dt, with_refraction=False)

    def _outdoor_progress(self, dt: datetime.datetime, peak_elevation: float) -> float:
        """Return the outdoor light at `dt`, before rounding the dark end."""
        elevation = self._elevation(dt)
        if elevation <= DARK_ELEVATION:
            return 0.0
        if elevation >= peak_elevation:
            return 1.0
        dark = log_illuminance(DARK_ELEVATION)
        peak = log_illuminance(peak_elevation)
        return min(1.0, (log_illuminance(elevation) - dark) / (peak - dark))

    def _day(self, date: datetime.date) -> _SolarDay:
        """Return the fades around the solar noon on `date` (UTC)."""
        if date not in self._days:
            if len(self._days) > 7:
                self._days.clear()
            self._days[date] = self._calculate_day(date)
        return self._days[date]

    def _calculate_day(self, date: datetime.date) -> _SolarDay:
        noon = astral.sun.noon(self.observer, date)
        highest = self._elevation(noon)
        peak_elevation = max(highest, MIN_PEAK_ELEVATION) * (
            1 - self.peak_flatness / 100
        )
        midnights = noon - _HALF_DAY, noon + _HALF_DAY
        light_nights = tuple(self._elevation(m) > DARK_ELEVATION for m in midnights)
        is_dark = highest <= DARK_ELEVATION
        darks = [
            (
                midnight
                if is_light or is_dark
                else _find_crossing(
                    lambda when: self._elevation(when) > DARK_ELEVATION,
                    noon,
                    midnight,
                )[1]
            )
            for midnight, is_light in zip(midnights, light_nights, strict=True)
        ]
        peaks = [
            (
                noon
                if highest <= peak_elevation
                else _find_crossing(
                    lambda when: self._elevation(when) >= peak_elevation,
                    noon,
                    midnight,
                )[0]
            )
            for midnight in midnights
        ]
        return _SolarDay(
            noon=noon,
            peak_elevation=peak_elevation,
            is_dark=is_dark,
            light_nights=(light_nights[0], light_nights[1]),
            morning=self._morning(noon, darks[0], peaks[0], light_nights[0]),
            evening=self._evening(noon, darks[1], peaks[1], light_nights[1]),
        )

    def _local_time(
        self,
        noon: datetime.datetime,
        time: datetime.time,
        days: int = 0,
    ) -> datetime.datetime:
        """Return a local time on the day of `noon`, in UTC."""
        date = noon.astimezone(self.timezone).date() + timedelta(days=days)
        return datetime.datetime.combine(date, time, self.timezone).astimezone(UTC)

    def _shortest(self, length: timedelta, *, is_light_night: bool) -> timedelta:
        """Return the shortest allowed duration of a fade that lasts `length` outdoors."""
        shortest = length / MAX_FADE_SPEED
        if is_light_night and self.boundaries.needs_darkness:
            return max(shortest, MIN_DURATION)
        return shortest

    def _morning(
        self,
        noon: datetime.datetime,
        outdoor_dark: datetime.datetime,
        outdoor_peak: datetime.datetime,
        is_light_night: bool,
    ) -> _Fade:
        """Fit the morning fade within its boundaries."""
        start, finish = outdoor_dark, outdoor_peak
        shortest = self._shortest(finish - start, is_light_night=is_light_night)
        earliest = self.boundaries.earliest_morning_fade_start
        latest = self.boundaries.latest_morning_fade_finish
        first = None if earliest is None else self._local_time(noon, earliest)
        last = None if latest is None else self._local_time(noon, latest)
        if last is not None and last < finish:
            finish = last
            # Start earlier if there is too little time, but not on the day before.
            midnight = min(start, self._local_time(noon, _MIDNIGHT))
            start = max(midnight, min(start, finish - shortest))
        if first is not None:
            start = max(start, first)
        finish = max(finish, start + shortest)
        if last is not None:
            # When the clocks go forward, a skipped local time can put `last` first.
            finish = max(start, min(finish, last))
        return _Fade(outdoor_dark, outdoor_peak, dark=start, peak=finish)

    def _evening(
        self,
        noon: datetime.datetime,
        outdoor_dark: datetime.datetime,
        outdoor_peak: datetime.datetime,
        is_light_night: bool,
    ) -> _Fade:
        """Fit the evening fade within its boundaries."""
        start, finish = outdoor_peak, outdoor_dark
        shortest = self._shortest(finish - start, is_light_night=is_light_night)
        earliest = self.boundaries.earliest_evening_fade_finish
        latest = self.boundaries.latest_evening_fade_finish
        # 00:00 is the end of this day, not its start.
        if earliest is not None:
            first = self._local_time(noon, earliest, days=earliest == _MIDNIGHT)
            finish = max(finish, first)
        if latest is not None:
            last = self._local_time(noon, latest, days=latest == _MIDNIGHT)
            finish = min(finish, last)
        start = min(start, finish - shortest)
        return _Fade(outdoor_dark, outdoor_peak, dark=finish, peak=start)

    def _fade_progress(
        self,
        day: _SolarDay,
        fade: _Fade,
        dt: datetime.datetime,
        *,
        is_light_night: bool,
    ) -> float:
        """Return the light level of one fade at `dt`, before rounding."""
        progress = self._outdoor_progress(fade.outdoor_time(dt), day.peak_elevation)
        if not (is_light_night and self.boundaries.needs_darkness):
            return progress
        # It does not get dark outside, so stretch the fade down to the minimum.
        highest = self._outdoor_progress(day.noon, day.peak_elevation)
        lowest = self._outdoor_progress(fade.outdoor_dark, day.peak_elevation)
        if highest - lowest < 1e-6:
            return highest * fade.position(dt)
        return max(0.0, (progress - lowest) / (highest - lowest) * highest)

    def _day_progress(self, day: _SolarDay, dt: datetime.datetime) -> float:
        """Return the light level of one solar day at `dt`, before rounding."""
        if day.is_dark:
            return 0.0
        before, after = day.light_nights
        # A boundary can move a fade past solar noon. The lower one then wins.
        return min(
            self._fade_progress(day, day.morning, dt, is_light_night=before),
            self._fade_progress(day, day.evening, dt, is_light_night=after),
        )

    def progress(self, dt: datetime.datetime) -> float:
        """Return the position on the curve at `dt`, between 0 and 1."""
        # The date of a solar noon in UTC can differ from the date of `dt`.
        days = [self._day(dt.date() + timedelta(days=n)) for n in (-1, 0, 1)]
        if self.boundaries == Boundaries():
            nearest = min(days, key=lambda day: abs(day.noon - dt))
            return round_dark_end(self._outdoor_progress(dt, nearest.peak_elevation))
        # A late evening fade can still run after solar midnight.
        return round_dark_end(
            max(
                self._day_progress(day, dt)
                for day in days
                if abs(day.noon - dt) <= 2 * _HALF_DAY
            ),
        )

    def night_fraction(self, dt: datetime.datetime) -> float | None:
        """Return the distance to solar midnight between two fades, squared.

        The value is 1 when the evening fade finishes and when the morning fade starts,
        and 0 at solar midnight. It is None during the day, and on nights that stay
        light or leave too little time.
        """
        days = [self._day(dt.date() + timedelta(days=n)) for n in range(-2, 3)]
        after = next(day for day in days if day.noon > dt)
        before = days[days.index(after) - 1]
        midnight = before.noon + (after.noon - before.noon) / 2
        # In the polar night, there is no fade to start from. On a night that stays light,
        # the fades meet at solar midnight, so there is no time between them.
        dusk = before.noon if before.is_dark else before.evening.dark
        dawn = after.noon if after.is_dark else after.morning.dark
        if (
            not dusk <= dt <= dawn
            or min(midnight - dusk, dawn - midnight) < MIN_DURATION
        ):
            return None
        edge = dusk if dt < midnight else dawn
        return ((dt - midnight) / (edge - midnight)) ** 2

    def earliest_start_before_dawn(self, year: int) -> timedelta:
        """Return how long before outdoor dawn a morning fade can start in `year`."""
        first = datetime.date(year, 1, 1)
        fades = [
            day.morning
            for day in (
                self._calculate_day(first + timedelta(days=n)) for n in range(0, 365, 7)
            )
            if not day.is_dark
        ]
        return max(
            (fade.outdoor_dark - fade.dark for fade in fades),
            default=timedelta(),
        )


def _find_crossing(
    condition: Callable[[datetime.datetime], bool],
    inside: datetime.datetime,
    outside: datetime.datetime,
) -> tuple[datetime.datetime, datetime.datetime]:
    """Find when `condition` changes, to within a second.

    It must hold at `inside`, not at `outside`, and change once between them. Return
    the last time that it holds and the first time that it does not.
    """
    while abs(outside - inside) > timedelta(seconds=1):
        middle = inside + (outside - inside) / 2
        if condition(middle):
            inside = middle
        else:
            outside = middle
    return inside, outside
