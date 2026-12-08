from datetime import date, timedelta

import pandas as pd
import pytest

import warm_cache
from weatherlib import cache


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, 'WEATHER_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(cache, 'VOLATILE_CACHE_DIR', str(tmp_path / 'recent'))
    monkeypatch.setattr(warm_cache, 'SLEEP_BETWEEN_FETCHES', 0)
    return tmp_path


def fake_api(monkeypatch, calls, rain=1.0, temp=10.0):
    def days(start, end):
        return pd.date_range(start, end, freq='D')

    def fetch_daily(lat, lon, start, end):
        calls.append(('daily', start, end))
        d = days(start, end)
        return {'daily': {'time': [x.strftime('%Y-%m-%d') for x in d],
                          'precipitation_sum': [rain] * len(d)}}

    def fetch_hourly(lat, lon, start, end):
        calls.append(('hourly', start, end))
        h = pd.date_range(start, pd.Timestamp(end) + timedelta(hours=23), freq='h')
        return {'hourly': {'time': [x.strftime('%Y-%m-%dT%H:%M') for x in h],
                           'temperature_2m': [temp] * len(h),
                           'is_day': [1 if 8 <= x.hour < 18 else 0 for x in h]}}

    monkeypatch.setattr(warm_cache, 'fetch_daily', fetch_daily)
    monkeypatch.setattr(warm_cache, 'fetch_hourly', fetch_hourly)


def read(kind, end):
    path = cache.get_cache_path('X', 1.0, 2.0, date(end.year, 1, 1), end, kind)
    return pd.read_csv(path, parse_dates=['date'])


def test_current_year_is_extended_incrementally(tmp_cache, monkeypatch):
    calls = []
    fake_api(monkeypatch, calls)
    day1 = date(2026, 3, 1)
    warm_cache.warm_current_year('X', 1.0, 2.0, day1)
    assert calls[0] == ('daily', '2026-01-01', '2026-03-01')

    calls.clear()
    fake_api(monkeypatch, calls, rain=2.0, temp=20.0)
    day2 = date(2026, 3, 2)
    warm_cache.warm_current_year('X', 1.0, 2.0, day2)
    # Only the trailing window is re-downloaded, not Jan 1..today.
    assert calls[0] == ('daily', (day1 - timedelta(days=warm_cache.REFETCH_DAYS)).isoformat(),
                        '2026-03-02')

    precip = read('precip_daily', day2)
    assert len(precip) == (day2 - date(2026, 1, 1)).days + 1
    assert precip['date'].is_monotonic_increasing
    refetched = warm_cache.REFETCH_DAYS + 2
    expected_total = (len(precip) - refetched) * 1.0 + refetched * 2.0
    assert precip['accumulated_precipitation'].iloc[-1] == pytest.approx(expected_total)

    daytime = read('daytime_daily', day2)
    assert len(daytime) == len(precip)
    assert daytime['daytime_temperature'].iloc[0] == 10.0
    assert daytime['daytime_temperature'].iloc[-1] == 20.0

    # Yesterday's files are gone.
    import os
    assert not os.path.exists(cache.get_cache_path('X', 1.0, 2.0, date(2026, 1, 1), day1, 'precip_daily'))


def test_historical_pass_respects_budget_and_stops_on_429(tmp_cache, monkeypatch):
    places = [('A', 1.0, 1.0), ('B', 2.0, 2.0), ('C', 3.0, 3.0)]
    warmed = []

    def fake_warm(city, lat, lon, start, end):
        if city == 'B':
            raise warm_cache.OpenMeteoRateLimited('429')
        warmed.append(city)
    monkeypatch.setattr(warm_cache, 'warm_historical', fake_warm)

    failures = []
    warm_cache.historical_pass(places, date(2027, 2, 1), budget=5, pause=0, failures=failures)
    assert warmed == ['A'] and failures == []   # C deferred, not failed

    warmed.clear()
    warm_cache.historical_pass([places[0], places[2]], date(2027, 2, 1), budget=1, pause=0,
                               failures=failures)
    assert warmed == ['A']


def test_historical_waits_for_january_to_settle(tmp_cache, monkeypatch):
    monkeypatch.setattr(warm_cache, 'warm_historical', lambda *a: pytest.fail('fetched'))
    warm_cache.historical_pass([('A', 1.0, 1.0)], date(2027, 1, 5), None, 0, [])


def test_explicit_city_args_are_trimmed():
    assert warm_cache.city_names([' Tokyo', ' Cape Town, ZA ', '']) == ['Tokyo', 'Cape Town, ZA']
