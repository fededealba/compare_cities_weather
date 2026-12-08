import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'api'))

import weather  # noqa: E402


@pytest.fixture
def built(monkeypatch):
    calls = []

    def build(city, lat, lon, start, end, cache_name=None):
        calls.append((city, lat, lon, cache_name))
        return {'city': city, 'warnings': []}
    monkeypatch.setattr(weather.service, 'build_city_payload', build)
    return calls


def run(city, lat, lon):
    return weather.run({'city': city, 'lat': lat, 'lon': lon,
                        'start': '2010-01-01', 'end': '2025-12-31'})


def test_picked_coordinates_reuse_the_cached_city(built):
    assert run('Paris', '48.8534', '2.3488')['dataFrom'] is None
    assert built == [('Paris', 48.8588897, 2.320041, 'Paris')]


@pytest.mark.parametrize('name', ['Mérida', 'Mérida, Yucatán, Mexico'])
def test_picked_place_wins_over_a_cached_namesake(built, name):
    # 'Merida' alone is cached as the Spanish one; the Mexican one was picked.
    assert run(name, '20.9670', '-89.6232')['dataFrom'] is None
    assert built[0][3] == 'Merida, mexico'


def test_neighbouring_city_is_disclosed(built):
    assert run('Montreuil', '48.8641', '2.4432')['dataFrom'] == 'Paris'


def test_uncached_place_keeps_its_own_coordinates(built):
    assert run('Ushuaia', '-54.8', '-68.3')['dataFrom'] is None
    assert built == [('Ushuaia', -54.8, -68.3, 'Ushuaia')]
