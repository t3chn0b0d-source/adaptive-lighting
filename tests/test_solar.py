"""Tests for the outdoor light curve of the `solar` modes."""

import datetime as dt
import itertools
from zoneinfo import ZoneInfo

import astral
import astral.sun
import pytest
from homeassistant.components.adaptive_lighting.color_and_brightness import (
    SunLightSettings,
)
from homeassistant.components.adaptive_lighting.solar import (
    DARK_ELEVATION,
    MIN_DURATION,
    ROUNDED_FRACTION,
    Boundaries,
    SolarCurve,
    log_illuminance,
    round_dark_end,
)

UTC = dt.UTC
SINGAPORE = astral.Observer(1.35, 103.82)
SYDNEY = astral.Observer(-33.87, 151.21)
BERLIN = astral.Observer(52.52, 13.4)
TROMSO = astral.Observer(69.65, 18.96)
CITIES = [
    pytest.param(SINGAPORE, id="singapore"),
    pytest.param(SYDNEY, id="sydney"),
    pytest.param(BERLIN, id="berlin"),
    pytest.param(TROMSO, id="tromso"),
]
KEYS = ("brightness_pct", "color_temp_kelvin")
DATES = [dt.date(2027, 3, 20), dt.date(2027, 6, 21), dt.date(2027, 12, 22)]


def _elevation(observer, when):
    return astral.sun.elevation(observer, when, with_refraction=False)


def _minutes(date, days=1):
    start = dt.datetime(date.year, date.month, date.day, tzinfo=UTC)
    return [start + dt.timedelta(minutes=m) for m in range(days * 24 * 60)]


def _fade_minutes(curve, date):
    """Return how long the light takes to fall from 95% to the minimum."""
    noon = astral.sun.noon(curve.observer, date)
    values = [curve.progress(noon + dt.timedelta(minutes=m)) for m in range(12 * 60)]
    return values.index(0.0) - next(i for i, v in enumerate(values) if v < 0.95)


def _settings(observer, **kwargs):
    defaults = {
        "name": "test",
        "astral_observer": observer,
        "adapt_until_sleep": False,
        "max_brightness": 90,
        "max_color_temp": 6000,
        "min_brightness": 10,
        "min_color_temp": 2500,
        "sleep_brightness": 1,
        "sleep_rgb_or_color_temp": "color_temp",
        "sleep_color_temp": 1500,
        "sleep_rgb_color": (255, 56, 0),
        "sunrise_time": None,
        "min_sunrise_time": None,
        "max_sunrise_time": None,
        "sunset_time": None,
        "min_sunset_time": None,
        "max_sunset_time": None,
        "brightness_mode_time_dark": dt.timedelta(seconds=900),
        "brightness_mode_time_light": dt.timedelta(seconds=3600),
        "brightness_mode": "solar",
        "color_temp_mode": "solar",
    }
    return SunLightSettings(**(defaults | kwargs))


def test_log_illuminance_matches_the_published_value():
    # Table A of the publication: 123,786 lux with the sun at the zenith.
    lux = 133_775 * 10 ** log_illuminance(90)
    assert lux == pytest.approx(123_786, rel=1e-3)


def test_log_illuminance_rises_with_the_sun():
    values = [log_illuminance(elevation / 10) for elevation in range(-60, 901)]
    assert values == sorted(values)


def test_round_dark_end_only_changes_the_dark_end():
    assert round_dark_end(0) == 0
    assert round_dark_end(ROUNDED_FRACTION) == ROUNDED_FRACTION
    assert round_dark_end(0.7) == 0.7
    values = [round_dark_end(i / 1000) for i in range(1001)]
    assert values == sorted(values)
    # The curve leaves the minimum gradually.
    assert values[1] < 0.0001


@pytest.mark.parametrize("observer", CITIES)
@pytest.mark.parametrize("date", DATES)
@pytest.mark.parametrize("flatness", [0, 25, 75, 100])
def test_progress_follows_the_elevation_without_jumps(observer, date, flatness):
    curve = SolarCurve(observer, flatness)
    whens = _minutes(date, days=2)
    values = [curve.progress(when) for when in whens]
    assert all(0 <= value <= 1 for value in values)
    assert max(abs(b - a) for a, b in itertools.pairwise(values)) < 0.07
    for when, value in zip(whens, values, strict=True):
        assert (value == 0) == (_elevation(observer, when) <= DARK_ELEVATION)


@pytest.mark.parametrize("observer", [SINGAPORE, SYDNEY, BERLIN])
@pytest.mark.parametrize("date", DATES)
def test_peak_at_solar_noon(observer, date):
    noon = astral.sun.noon(observer, date)
    hour = dt.timedelta(hours=1)
    pointed, flat = SolarCurve(observer, 0), SolarCurve(observer, 50)
    assert pointed.progress(noon) == pytest.approx(1, abs=1e-4)
    assert pointed.progress(noon - hour) < 1
    assert pointed.progress(noon + hour) < 1
    assert flat.progress(noon - hour) == flat.progress(noon + hour) == 1


def test_fade_length_follows_the_season():
    march, june, _ = (_fade_minutes(SolarCurve(BERLIN), date) for date in DATES)
    assert june > march + 60
    # The seasons are reversed in the southern hemisphere.
    _, june, december = (_fade_minutes(SolarCurve(SYDNEY), date) for date in DATES)
    assert december > june
    # Near the equator, the fade hardly changes.
    fades = [_fade_minutes(SolarCurve(SINGAPORE), date) for date in DATES]
    assert max(fades) - min(fades) < 20


def test_far_north_without_sunrise_or_sunset():
    curve = SolarCurve(TROMSO, 25)
    midnight_sun = [curve.progress(when) for when in _minutes(DATES[1])]
    assert min(midnight_sun) > 0.6
    assert max(midnight_sun) == 1
    polar_night = [curve.progress(when) for when in _minutes(DATES[2])]
    assert min(polar_night) == 0
    assert 0.3 < max(polar_night) < 0.5


def test_flatness_widens_the_peak_on_short_days():
    curves = [SolarCurve(astral.Observer(60, 0), f) for f in (0, 25, 50, 75, 100)]
    whens = _minutes(DATES[2])
    near_peak = [sum(curve.progress(w) >= 0.95 for w in whens) for curve in curves]
    assert near_peak == sorted(near_peak)
    assert near_peak[0] == 0
    assert near_peak[-1] > 5 * 60


def test_curves_are_independent_and_use_the_configured_range():
    settings = _settings(BERLIN)
    noon = astral.sun.noon(BERLIN, DATES[0])
    at_noon = settings.brightness_and_color(noon, is_sleep=False)
    assert at_noon["brightness_pct"] == pytest.approx(90, abs=0.01)
    assert at_noon["color_temp_kelvin"] == 6000
    night = settings.brightness_and_color(
        noon + dt.timedelta(hours=12),
        is_sleep=False,
    )
    assert night["brightness_pct"] == 10
    assert night["color_temp_kelvin"] == 2500
    # With the default flatness, only the brightness has a plateau.
    later = settings.brightness_and_color(noon + dt.timedelta(hours=2), is_sleep=False)
    assert later["brightness_pct"] == 90
    assert later["color_temp_kelvin"] < 6000


def test_inverted_range():
    settings = _settings(BERLIN, min_brightness=90, max_brightness=10)
    noon = astral.sun.noon(BERLIN, DATES[0])
    assert settings.brightness_pct(noon, is_sleep=False) == pytest.approx(10, abs=0.01)
    midnight = noon + dt.timedelta(hours=12)
    assert settings.brightness_pct(midnight, is_sleep=False) == 90


def test_sleep_mode_overrides_the_curve():
    settings = _settings(BERLIN)
    noon = astral.sun.noon(BERLIN, DATES[0])
    asleep = settings.brightness_and_color(noon, is_sleep=True)
    assert asleep["brightness_pct"] == 1
    assert asleep["color_temp_kelvin"] == 1500


@pytest.mark.parametrize("sleep_type", ["color_temp", "rgb_color"])
def test_transition_until_sleep(sleep_type):
    settings = _settings(
        BERLIN,
        adapt_until_sleep=True,
        sleep_rgb_or_color_temp=sleep_type,
    )
    noon = astral.sun.noon(BERLIN, DATES[0])
    results = [
        settings.brightness_and_color(noon + dt.timedelta(minutes=m), is_sleep=False)
        for m in range(24 * 60)
    ]
    kelvins = [result["color_temp_kelvin"] for result in results]
    # Cooler to warmer until solar midnight, then back, without a jump.
    assert kelvins[720] == pytest.approx(1500, abs=5)
    assert kelvins[:721] == sorted(kelvins[:721], reverse=True)
    assert kelvins[720:] == sorted(kelvins[720:])
    steps = [abs(b - a) for a, b in itertools.pairwise(kelvins)]
    assert max(steps) < 0.07 * (6000 - 2500)
    assert results[720]["force_rgb_color"] == (sleep_type == "rgb_color")


def test_transition_until_sleep_on_polar_days():
    settings = _settings(TROMSO, adapt_until_sleep=True)
    noon = astral.sun.noon(TROMSO, DATES[1])
    kelvin = settings.brightness_and_color(
        noon + dt.timedelta(hours=12),
        is_sleep=False,
    )
    assert kelvin["color_temp_kelvin"] > 2500

    # At this latitude, it stays dark all day in midwinter.
    far_north = astral.Observer(78.22, 15.65)
    settings = _settings(far_north, adapt_until_sleep=True)
    noon = astral.sun.noon(far_north, DATES[2])
    kelvins = [
        settings.brightness_and_color(noon + dt.timedelta(hours=h), is_sleep=False)[
            "color_temp_kelvin"
        ]
        for h in range(-12, 13)
    ]
    assert kelvins[12] == 2500
    assert kelvins[0] == kelvins[24] == pytest.approx(1500, abs=5)


@pytest.mark.parametrize("observer", [SINGAPORE, SYDNEY, BERLIN])
@pytest.mark.parametrize("date", DATES)
def test_night_fraction_is_zero_at_every_solar_midnight(observer, date):
    # In Sydney, solar noon falls on a different UTC date than most of the daylight.
    curve = SolarCurve(observer)
    noon = astral.sun.noon(observer, date)
    assert curve.night_fraction(noon) is None
    for hours in (-12, 12):
        midnight = noon + dt.timedelta(hours=hours)
        assert curve.night_fraction(midnight) == pytest.approx(0, abs=1e-4)
        for minutes in (-60, 60):
            near = curve.night_fraction(midnight + dt.timedelta(minutes=minutes))
            assert 0 < near < 0.2


BERLIN_TZ = ZoneInfo("Europe/Berlin")
TROMSO_TZ = ZoneInfo("Europe/Oslo")
MARCH, JUNE, DECEMBER = DATES


def _times(**times):
    return Boundaries(**{name: dt.time(*time) for name, time in times.items()})


def _local_day(curve, date):
    """Return the curve for each minute of a local day."""
    start = dt.datetime.combine(date, dt.time(), curve.timezone).astimezone(UTC)
    return [curve.progress(start + dt.timedelta(minutes=m)) for m in range(24 * 60)]


def _berlin(date, flatness=25, **times):
    return _local_day(SolarCurve(BERLIN, flatness, _times(**times), BERLIN_TZ), date)


def _largest_step(values):
    return max(abs(b - a) for a, b in itertools.pairwise(values))


def test_boundaries_do_nothing_when_the_fade_is_within_them():
    wide = {
        "earliest_morning_fade_start": (5,),
        "latest_morning_fade_finish": (11, 30),
        "earliest_evening_fade_finish": (17,),
        "latest_evening_fade_finish": (22,),
    }
    natural = _berlin(MARCH)
    assert _berlin(MARCH, **wide) == pytest.approx(natural, abs=1e-3)


def test_earliest_morning_fade_start():
    natural = _berlin(JUNE)
    values = _berlin(JUNE, earliest_morning_fade_start=(6,))
    assert natural[6 * 60] > 0.7
    assert values[: 6 * 60 + 1] == [0] * (6 * 60 + 1)
    assert values[6 * 60 + 5] > 0
    # The light catches up without a jump, and the evening does not change.
    assert _largest_step(values) < 0.05
    assert values[12 * 60 :] == pytest.approx(natural[12 * 60 :], abs=1e-3)


def test_latest_morning_fade_finish():
    values = _berlin(DECEMBER, latest_morning_fade_finish=(7, 30))
    assert _berlin(DECEMBER)[7 * 60 + 30] < 0.05
    assert values[7 * 60 + 29] < 1
    assert values[7 * 60 + 30] == 1
    # At most twice as fast as outdoors, so it starts before natural dawn.
    outdoors = sum(0 < value < 1 for value in _berlin(DECEMBER)[: 12 * 60])
    indoors = sum(0 < value < 1 for value in values[: 12 * 60])
    assert indoors == pytest.approx(outdoors / 2, abs=2)
    assert _largest_step(values) < 0.06


def test_earliest_evening_fade_finish():
    natural = _berlin(DECEMBER)
    values = _berlin(DECEMBER, earliest_evening_fade_finish=(21,))
    assert natural[17 * 60] == 0
    assert values[21 * 60 - 1] > 0
    assert values[21 * 60] == 0
    # It leaves the outdoor light gradually from the natural start.
    start = next(m for m in range(12 * 60, 24 * 60) if natural[m] < 1)
    assert values[start - 5] == 1
    assert values[start + 10] < 1
    assert values[: 12 * 60] == pytest.approx(natural[: 12 * 60], abs=1e-3)


@pytest.mark.parametrize("finish", [(21,), (19, 30)])
def test_latest_evening_fade_finish(finish):
    values = _berlin(JUNE, latest_evening_fade_finish=finish)
    minute = finish[0] * 60 + (finish[1] if len(finish) > 1 else 0)
    assert values[minute - 1] > 0
    assert values[minute:] == [0] * (24 * 60 - minute)
    assert _largest_step(values) < 0.06


def test_midnight_is_the_end_of_the_day_in_the_evening():
    values = _berlin(DECEMBER, earliest_evening_fade_finish=(0,))
    assert values[23 * 60 + 55] > 0
    assert values[0] == 0


def test_latest_evening_fade_finish_at_midnight():
    # In June, natural dusk in Oslo is after midnight.
    oslo = astral.Observer(59.91, 10.75)
    boundaries = _times(latest_evening_fade_finish=(0,))
    natural = _local_day(SolarCurve(oslo, 25, timezone=TROMSO_TZ), JUNE)
    values = _local_day(SolarCurve(oslo, 25, boundaries, TROMSO_TZ), JUNE)
    assert natural[0] > 0.05
    assert values[0] == 0
    assert natural[23 * 60] > values[23 * 60] > 0


def test_boundaries_apply_to_the_local_date():
    # Solar noon in Samoa is on the day before in UTC.
    samoa = astral.Observer(-13.83, -171.77)
    timezone = ZoneInfo("Pacific/Apia")
    boundaries = _times(latest_evening_fade_finish=(18,))
    values = _local_day(SolarCurve(samoa, 25, boundaries, timezone), DECEMBER)
    assert values[12 * 60] == 1
    assert values[18 * 60 - 1] > 0
    assert values[18 * 60 :] == [0] * 6 * 60


def test_equal_evening_boundaries_fix_the_finish():
    finish = {
        "earliest_evening_fade_finish": (21,),
        "latest_evening_fade_finish": (21,),
    }
    for date in DATES:
        values = _berlin(date, **finish)
        assert values[21 * 60 - 1] > 0
        assert values[21 * 60] == 0


def test_two_morning_boundaries_win_over_the_speed_limit():
    values = _berlin(
        DECEMBER,
        earliest_morning_fade_start=(7,),
        latest_morning_fade_finish=(7, 30),
    )
    assert values[7 * 60] == 0
    assert values[7 * 60 + 30] == 1


def test_a_morning_fade_does_not_start_on_the_day_before():
    curve = SolarCurve(
        BERLIN,
        0,
        _times(latest_morning_fade_finish=(1,)),
        BERLIN_TZ,
    )
    values = _local_day(curve, DECEMBER)
    assert values[0] == 0
    assert values[60] == pytest.approx(1, abs=1e-6)
    assert _local_day(curve, DECEMBER - dt.timedelta(days=1))[22 * 60 :] == [0] * 120


def test_fades_that_cross_noon_turn_around_smoothly():
    # The morning fade needs until after solar noon to catch up.
    values = _berlin(JUNE, flatness=0, earliest_morning_fade_start=(9, 30))
    peak = values.index(max(values))
    assert max(values) < 1
    assert values[:peak] == sorted(values[:peak])
    assert values[peak:] == sorted(values[peak:], reverse=True)
    assert _largest_step(values) < 0.05


@pytest.mark.parametrize("date", [dt.date(2027, 3, 28), dt.date(2027, 10, 31)])
def test_boundaries_use_local_time_when_the_clocks_change(date):
    times = {
        "earliest_morning_fade_start": dt.time(7),
        "latest_evening_fade_finish": dt.time(17),
    }
    curve = SolarCurve(BERLIN, 25, Boundaries(**times), BERLIN_TZ)
    minute = dt.timedelta(minutes=1)
    start, finish = (
        dt.datetime.combine(date, time, BERLIN_TZ).astimezone(UTC)
        for time in times.values()
    )
    assert curve.progress(start) == 0
    assert curve.progress(start + 5 * minute) > 0
    assert curve.progress(finish - minute) > 0
    assert curve.progress(finish) == 0


@pytest.mark.parametrize("finish", [(3, 15), (3, 30)])
def test_morning_boundaries_in_the_hour_that_the_clocks_skip(finish):
    # 02:30 does not exist on this day. It means 03:30, so no time is left for a fade.
    boundaries = _times(
        earliest_morning_fade_start=(2, 30),
        latest_morning_fade_finish=finish,
    )
    curve = SolarCurve(BERLIN, 25, boundaries, BERLIN_TZ)
    start = dt.datetime(2027, 3, 28, 1, 30, tzinfo=UTC)
    # It stays dark until then, and does not turn bright on the evening before.
    night = [curve.progress(start - dt.timedelta(minutes=m)) for m in range(1, 7 * 60)]
    assert set(night) == {0}
    assert curve.progress(start) == 1


@pytest.mark.parametrize("flatness", [0, 25, 100])
def test_boundaries_reach_the_minimum_when_it_stays_light_outside(flatness):
    boundaries = _times(
        earliest_morning_fade_start=(6,),
        latest_evening_fade_finish=(22,),
    )
    assert min(_local_day(SolarCurve(TROMSO, flatness), JUNE)) > 0.5
    curve = SolarCurve(TROMSO, flatness, boundaries, TROMSO_TZ)
    values = _local_day(curve, JUNE)
    assert values[22 * 60 :] == [0] * 120
    assert values[: 6 * 60] == [0] * 6 * 60
    assert max(values) == pytest.approx(1, abs=1e-6)
    assert _largest_step(values) < 0.07
    # One of the two is enough.
    evening = _times(latest_evening_fade_finish=(22,))
    values = _local_day(SolarCurve(TROMSO, flatness, evening, TROMSO_TZ), JUNE)
    assert values[22 * 60] == 0
    morning = _times(earliest_morning_fade_start=(6,))
    values = _local_day(SolarCurve(TROMSO, flatness, morning, TROMSO_TZ), JUNE)
    assert values[6 * 60] == 0
    # Other boundaries do not force darkness.
    other = _times(earliest_evening_fade_finish=(22,))
    assert min(_local_day(SolarCurve(TROMSO, 25, other, TROMSO_TZ), JUNE)) > 0.5


def test_boundaries_in_the_polar_night():
    far_north = astral.Observer(78.22, 15.65)
    boundaries = _times(latest_morning_fade_finish=(8,))
    values = _local_day(SolarCurve(far_north, 25, boundaries, TROMSO_TZ), DECEMBER)
    assert set(values) == {0}


@pytest.mark.parametrize("observer", CITIES)
def test_no_jump_from_one_day_to_the_next(observer):
    boundaries = _times(
        earliest_morning_fade_start=(6,),
        latest_morning_fade_finish=(8,),
        earliest_evening_fade_finish=(21,),
        latest_evening_fade_finish=(23,),
    )
    curve = SolarCurve(observer, 25, boundaries, ZoneInfo("Europe/Berlin"))
    start = dt.datetime(2027, 1, 1, tzinfo=UTC)
    # A step that is not a whole part of a day checks all times over the year.
    for number in range(1200):
        when = start + number * dt.timedelta(hours=7, minutes=17)
        step = curve.progress(when + dt.timedelta(minutes=1)) - curve.progress(when)
        assert abs(step) < 0.08


@pytest.mark.parametrize(
    ("times", "problem"),
    [
        ({}, None),
        ({"latest_morning_fade_finish": (12,)}, None),
        ({"earliest_morning_fade_start": (12, 1)}, "morning fade times"),
        ({"latest_evening_fade_finish": (0,)}, None),
        ({"latest_evening_fade_finish": (0, 30)}, "evening fade times"),
        ({"earliest_evening_fade_finish": (11, 59)}, "evening fade times"),
        (
            {
                "earliest_morning_fade_start": (7,),
                "latest_morning_fade_finish": (7,),
            },
            "earliest morning start",
        ),
        (
            {
                "earliest_evening_fade_finish": (22,),
                "latest_evening_fade_finish": (21,),
            },
            "earliest evening finish",
        ),
        (
            {
                "earliest_evening_fade_finish": (0,),
                "latest_evening_fade_finish": (23,),
            },
            "earliest evening finish",
        ),
        (
            {
                "earliest_evening_fade_finish": (22,),
                "latest_evening_fade_finish": (0,),
            },
            None,
        ),
    ],
)
def test_problems_with_boundaries(times, problem):
    found = _times(**times).problem()
    assert found is None if problem is None else problem in found


def test_has_short_morning():
    start = {"earliest_morning_fade_start": (6,)}
    assert not _times(**start).has_short_morning()
    assert _times(**start, latest_morning_fade_finish=(7, 29)).has_short_morning()
    assert not _times(**start, latest_morning_fade_finish=(7, 30)).has_short_morning()


def test_earliest_start_before_dawn():
    def early(flatness, *finish):
        times = _times(latest_morning_fade_finish=finish)
        curve = SolarCurve(BERLIN, flatness, times, BERLIN_TZ)
        return curve.earliest_start_before_dawn(2027)

    assert early(25, 11) == dt.timedelta()
    assert dt.timedelta() < early(25, 8, 30) < early(25, 7) < early(0, 7)


def test_sleep_blend_waits_for_the_end_of_the_evening_fade():
    def night(**times):
        curve = SolarCurve(BERLIN, 0, _times(**times), BERLIN_TZ)
        start = dt.datetime.combine(DECEMBER, dt.time(12), BERLIN_TZ).astimezone(UTC)
        whens = [start + dt.timedelta(minutes=m) for m in range(24 * 60)]
        return [(curve.progress(when), curve.night_fraction(when)) for when in whens]

    for times in (
        {},
        {"earliest_evening_fade_finish": (21,)},
        {"earliest_evening_fade_finish": (21,), "earliest_morning_fade_start": (9,)},
    ):
        values = night(**times)
        blending = [fraction for _, fraction in values if fraction is not None]
        # It uses the whole time between the two fades, and only that time.
        assert all((level == 0) == (part is not None) for level, part in values)
        assert blending[0] == pytest.approx(1, abs=0.02)
        assert blending[-1] == pytest.approx(1, abs=0.02)
        assert min(blending) < 1e-4


def test_no_sleep_blend_without_enough_time():
    midnight = astral.sun.noon(BERLIN, DECEMBER) + dt.timedelta(hours=12)
    late = _times(earliest_evening_fade_finish=(23, 30))
    curve = SolarCurve(BERLIN, 25, late, BERLIN_TZ)
    assert SolarCurve(BERLIN, 25).night_fraction(midnight) is not None
    assert curve.night_fraction(midnight) is None
    assert dt.timedelta(minutes=30) < MIN_DURATION


@pytest.mark.parametrize("observer", CITIES)
@pytest.mark.parametrize("date", DATES)
@pytest.mark.parametrize(
    ("options", "floor"),
    [
        ({"intensity_floor": "minimum"}, (10, 2500)),
        ({"intensity_floor": "sleep"}, (1, 1500)),
        # The color can then go below the minimum, so the sleep settings are the floor.
        ({"intensity_floor": "minimum", "adapt_until_sleep": True}, (1, 1500)),
    ],
)
def test_intensity_scales_the_curve(observer, date, options, floor):
    levels = [
        _settings(observer, intensity=intensity, **options)
        for intensity in (0, 50, 100)
    ]
    for when in _minutes(date)[::30]:
        zero, half, full = (
            [settings.brightness_and_color(when, is_sleep=False)[key] for key in KEYS]
            for settings in levels
        )
        assert zero == list(floor)
        middle = [(low + high) / 2 for low, high in zip(zero, full, strict=True)]
        assert half == pytest.approx(middle, abs=0.51)


@pytest.mark.parametrize("intensity", [0, 50])
def test_sleep_mode_ignores_intensity_and_boundaries(intensity):
    settings = _settings(
        BERLIN,
        intensity=intensity,
        intensity_floor="minimum",
        brightness_earliest_evening_fade_finish=dt.time(21),
        color_temp_earliest_morning_fade_start=dt.time(9),
    )
    for when in _minutes(DECEMBER)[::60]:
        asleep = settings.brightness_and_color(when, is_sleep=True)
        assert [asleep[key] for key in KEYS] == [1, 1500]
