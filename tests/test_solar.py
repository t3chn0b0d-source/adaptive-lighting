"""Tests for the outdoor light curve of the `solar` modes."""

import datetime as dt
import itertools

import astral
import astral.sun
import pytest
from homeassistant.components.adaptive_lighting.color_and_brightness import (
    SunLightSettings,
)
from homeassistant.components.adaptive_lighting.solar import (
    DARK_ELEVATION,
    ROUNDED_FRACTION,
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
