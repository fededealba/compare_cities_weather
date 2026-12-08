from datetime import date, timedelta

import pandas as pd
import pytest
import requests

from weatherlib import cache, geocode, service


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, 'WEATHER_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(cache, 'VOLATILE_CACHE_DIR', str(tmp_path / 'recent'))
    return tmp_path


@pytest.fixture
def no_network(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError('unexpected network call')
    monkeypatch.setattr(requests, 'get', boom)


def touch(path):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame({'x': [1]}).to_csv(path, index=False)


# --- volatility is by calendar year -------------------------------------------

def test_last_year_end_is_settled_even_in_early_january(monkeypatch):
    class FakeDatetime(cache.datetime):
        @classmethod
        def today(cls):
            return cls(2027, 1, 3)
    monkeypatch.setattr(cache, 'datetime', FakeDatetime)
    assert not cache.is_volatile_range(date(2026, 12, 31))
    assert cache.is_volatile_range(date(2027, 1, 2))


# --- geocoding resolves to the canonical cached name ---------------------------

@pytest.mark.parametrize('typed', ['Paris', 'paris', ' PARIS '])
def test_cached_names_resolve_without_network(typed, no_network):
    name, lat, lon, cached = geocode.resolve(typed)
    assert (name, cached) == ('Paris', True)


def test_accents_are_ignored(no_network):
    assert geocode.resolve('São Paulo')[0] == 'Sao Paulo'


def test_aliases_map_to_first_entry_at_same_point(no_network):
    assert geocode.resolve('merida mexico')[0] == 'Merida, mexico'


def test_live_result_near_cached_city_reuses_it(monkeypatch):
    # Open-Meteo puts Paris ~2 km from the Nominatim point in city_cache.csv.
    monkeypatch.setattr(geocode, '_open_meteo_geocode',
                        lambda q: {'latitude': 48.85341, 'longitude': 2.3488})
    monkeypatch.setattr(geocode, '_try_write_cache', lambda *a: pytest.fail('wrote cache'))
    name, lat, lon, cached = geocode.resolve('Paris, France')
    assert (name, lat, lon, cached) == ('Paris', 48.8588897, 2.320041, True)


def test_live_result_far_from_everything_keeps_typed_name(monkeypatch):
    monkeypatch.setattr(geocode, '_open_meteo_geocode',
                        lambda q: {'latitude': -54.8, 'longitude': -68.3})
    monkeypatch.setattr(geocode, '_try_write_cache', lambda *a: None)
    assert geocode.resolve('Ushuaia')[:3] == ('Ushuaia', -54.8, -68.3)


# --- New Year fallback to the previous baseline --------------------------------

def _baseline(city, end):
    for kind in service.BASELINE_KINDS:
        touch(cache.get_cache_path(city, 1.0, 2.0, date(2010, 1, 1), end, kind))


def test_falls_back_to_previous_baseline_until_new_one_exists(tmp_cache):
    today = date(2027, 1, 20)
    _baseline('X', date(2025, 12, 31))
    end, note = service._settled_end('X', 1.0, 2.0, date(2010, 1, 1), date(2026, 12, 31), today)
    assert end == date(2025, 12, 31) and '2010-2025' in note

    _baseline('X', date(2026, 12, 31))
    assert service._settled_end('X', 1.0, 2.0, date(2010, 1, 1), date(2026, 12, 31), today) \
        == (date(2026, 12, 31), None)


def test_no_fallback_for_other_ranges(tmp_cache):
    _baseline('X', date(2025, 12, 31))
    end, note = service._settled_end('X', 1.0, 2.0, date(2010, 1, 1), date(2026, 6, 30),
                                     date(2027, 1, 20))
    assert (end, note) == (date(2026, 6, 30), None)


# --- pruning --------------------------------------------------------------------

def test_prune_old_ranges_keeps_newer_and_other_cities(tmp_cache):
    old = cache.get_cache_path('X', 1.0, 2.0, date(2010, 1, 1), date(2024, 12, 31), 'monthly')
    new = cache.get_cache_path('X', 1.0, 2.0, date(2010, 1, 1), date(2025, 12, 31), 'monthly')
    other = cache.get_cache_path('Y', 1.0, 2.0, date(2010, 1, 1), date(2024, 12, 31), 'monthly')
    for p in (old, new, other):
        touch(p)
    cache.prune_old_ranges('X', 1.0, 2.0, date(2010, 1, 1), date(2025, 12, 31))
    import os
    assert not os.path.exists(old) and os.path.exists(new) and os.path.exists(other)


def test_prune_stale_recent(tmp_cache):
    recent = tmp_cache / 'recent'
    stale = recent / 'x_1.0000_2.0000_2026-01-01_2026-12-31_precip_daily.csv'
    fresh = recent / 'x_1.0000_2.0000_2027-01-01_2027-01-05_precip_daily.csv'
    touch(str(stale)); touch(str(fresh))
    cache.prune_stale_recent(date(2027, 1, 5))
    assert not stale.exists() and fresh.exists()


# --- the committed cache serves the default view with no network ---------------

def _freeze_today(monkeypatch, day):
    class FakeDatetime(cache.datetime):
        @classmethod
        def today(cls):
            return cls(day.year, day.month, day.day)
    monkeypatch.setattr(cache, 'datetime', FakeDatetime)
    monkeypatch.setattr(service, 'datetime', FakeDatetime)


def _newest_committed_end(city, lat, lon):
    for year in (date.today().year, date.today().year - 1):
        end = cache.latest_recent_end(city, lat, lon, date(year, 1, 1),
                                      ['precip_daily', 'daytime_daily'])
        if end:
            return end
    pytest.skip('no committed current-year series')


@pytest.mark.parametrize('lag', [0, 1, service.MAX_RECENT_LAG_DAYS])
def test_default_view_served_from_committed_cache(no_network, monkeypatch, lag):
    """Also before the day's warm run has landed (lag > 0)."""
    lat, lon = 48.8588897, 2.320041
    newest = _newest_committed_end('Paris', lat, lon)
    today = newest + timedelta(days=lag)
    if today.year != newest.year:
        pytest.skip('lag crosses New Year')
    _freeze_today(monkeypatch, today)
    payload = service.build_city_payload(
        'Paris, France', lat, lon, date(2010, 1, 1), date(today.year - 1, 12, 31),
        cache_name='Paris')
    assert len(payload['monthly']) == 12
    assert payload['records'] is not None
    for key in ('daytimeThisYear', 'precipThisYear', 'daytimeClimatology', 'precipClimatology'):
        assert payload['currentYear'][key], key


def test_too_old_recent_series_is_not_served(tmp_cache, monkeypatch):
    _freeze_today(monkeypatch, date(2026, 6, 10))
    touch(cache.get_cache_path('X', 1.0, 2.0, date(2026, 1, 1), date(2026, 6, 1), 'precip_daily'))
    fetcher = service._CityFetcher('X', 1.0, 2.0)
    assert fetcher._recent_daily(date(2026, 1, 1), date(2026, 6, 10), 'precip_daily') is None
