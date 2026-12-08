"""Turn a city name into coordinates.

Lookup order:

1. the committed ``city_cache.csv`` (instant, no network) -- authoritative for
   the cities already in ``weather_cache/``;
2. the Open-Meteo geocoding API.

Nominatim is deliberately not used here. Its usage policy disallows this kind of
serverless/bulk traffic and it rate-limits or outright blocks shared cloud IPs
(which is what Vercel functions run on), which showed up as 429s. Open-Meteo's
geocoder is built for app use, needs no key, and shares a vendor with the weather
data. ``app.py`` still uses geopy/Nominatim; that dependency now lives only in
``requirements-streamlit.txt``.
"""
import math
import os
import time
import unicodedata

import pandas as pd
import requests

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CITY_CACHE_FILE = os.path.join(_ROOT, 'city_cache.csv')

_GEOCODE_URL = 'https://geocoding-api.open-meteo.com/v1/search'
_TIMEOUT = (5, 15)
_RETRY_WAITS = (2.0, 6.0)

# A live geocoding result this close to a cached city reuses that city's cache
# entry. Geocoders disagree by a few km on where a city "is" (Nominatim and
# Open-Meteo put Paris ~2 km apart), which is far below the reanalysis grid
# the weather data comes from, so the cached data is the same place.
_SAME_PLACE_KM = 15.0


class GeocodeError(RuntimeError):
    """Raised when a city name cannot be resolved to a place."""


class GeocodeUnavailable(RuntimeError):
    """Raised when the geocoding service is unreachable or rate-limiting us."""


def normalize_city_key(city_name):
    """Normalize a city name for cache lookups so 'Merida, mexico' and
    'merida mexico' resolve to the same cached entry."""
    # Strip accents too, so 'São Paulo' finds the cached 'Sao Paulo'.
    decomposed = unicodedata.normalize('NFKD', city_name.lower())
    unaccented = "".join(c for c in decomposed if not unicodedata.combining(c))
    cleaned = "".join(c if c.isalnum() else ' ' for c in unaccented)
    return " ".join(cleaned.split())


def _read_city_cache():
    if not os.path.exists(CITY_CACHE_FILE):
        return None
    cache = pd.read_csv(CITY_CACHE_FILE)
    return None if cache.empty else cache


def _canonical(cache, row):
    """The first cached row at the same coordinates as ``row``.

    ``city_cache.csv`` holds aliases ('Merida, mexico' and 'merida mexico' are
    the same point). Weather cache files are keyed by name, so every alias has
    to map to one name -- the first, which is the one the warm-cache job warms.
    """
    same = cache[(cache['lat'] == row['lat']) & (cache['lon'] == row['lon'])]
    first = same.iloc[0] if not same.empty else row
    return str(first['city']), float(first['lat']), float(first['lon'])


def _lookup_cache(city_name):
    """Return ``(canonical_name, lat, lon)`` for a cached name, or None."""
    cache = _read_city_cache()
    if cache is None:
        return None
    match = cache[cache['city'].map(normalize_city_key) == normalize_city_key(city_name)]
    if match.empty:
        return None
    return _canonical(cache, match.iloc[0])


def _distance_km(lat1, lon1, lat2, lon2):
    """Equirectangular approximation; plenty accurate at city scale."""
    x = math.radians(lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
    y = math.radians(lat2 - lat1)
    return 6371.0 * math.hypot(x, y)


def nearest_cached(lat, lon):
    """The cached city within ``_SAME_PLACE_KM`` of a point, or None."""
    cache = _read_city_cache()
    if cache is None:
        return None
    distances = [_distance_km(lat, lon, float(r['lat']), float(r['lon']))
                 for _, r in cache.iterrows()]
    best = min(range(len(distances)), key=distances.__getitem__)
    if distances[best] > _SAME_PLACE_KM:
        return None
    return _canonical(cache, cache.iloc[best])


def _try_write_cache(city_name, lat, lon):
    """Best effort: silently give up on a read-only filesystem (e.g. Vercel)."""
    try:
        new_row = pd.DataFrame([{'city': city_name, 'lat': lat, 'lon': lon}])
        header = not os.path.exists(CITY_CACHE_FILE)
        new_row.to_csv(CITY_CACHE_FILE, mode='a', header=header, index=False)
    except OSError:
        pass


def _pick_result(results, hint):
    """Prefer a result whose country/region matches the text after the comma."""
    if hint:
        hint = hint.lower()
        for r in results:
            fields = (str(r.get('country', '')).lower(),
                      str(r.get('admin1', '')).lower(),
                      str(r.get('country_code', '')).lower())
            if any(hint == f or hint in f for f in fields):
                return r
    return results[0]


def _open_meteo_geocode(query):
    name = query.split(',')[0].strip()
    hint = query.split(',', 1)[1].strip() if ',' in query else ''
    params = {'name': name, 'count': 10, 'language': 'en', 'format': 'json'}

    last_error = None
    for attempt in range(len(_RETRY_WAITS) + 1):
        try:
            resp = requests.get(_GEOCODE_URL, params=params, timeout=_TIMEOUT)
        except requests.RequestException:
            last_error = GeocodeUnavailable("Geocoding service unavailable, please try again later.")
        else:
            if resp.status_code == 200:
                results = resp.json().get('results') or []
                if not results:
                    raise GeocodeError(
                        f"Could not locate '{query}'. Try just the city name, or add a country.")
                return _pick_result(results, hint)
            if resp.status_code == 429:
                last_error = GeocodeUnavailable(
                    "Geocoding is rate-limited right now, please try again in a moment.")
            else:
                last_error = GeocodeUnavailable(f"Geocoding service error ({resp.status_code}).")

        if attempt < len(_RETRY_WAITS):
            time.sleep(_RETRY_WAITS[attempt])

    raise last_error


def same_name(a, b):
    """Loosely, whether two names are the same city: 'Mérida' ~ 'Merida, mexico'."""
    a, b = (normalize_city_key(name.split(',')[0]) for name in (a, b))
    return f'{a} '.startswith(f'{b} ') or f'{b} '.startswith(f'{a} ')


def resolve(city_name):
    """Return ``(cache_name, lat, lon, from_cache)`` for a city name.

    ``cache_name`` is the name weather cache files are keyed by. For a cached
    city it is the canonical cached spelling, so 'Paris, France' or 'paris'
    reuse the files warmed for 'Paris' instead of triggering a live multi-decade
    fetch. A name that is not cached is geocoded live; if it lands next to a
    cached city that city is used, otherwise the typed name is.

    Raises GeocodeError if the name cannot be resolved, GeocodeUnavailable if the
    geocoding service is down or rate-limiting.
    """
    city_name = (city_name or "").strip()
    if not city_name:
        raise GeocodeError("Please enter a city name.")

    cached = _lookup_cache(city_name)
    if cached is not None:
        return cached[0], cached[1], cached[2], True

    result = _open_meteo_geocode(city_name)
    lat, lon = float(result['latitude']), float(result['longitude'])
    nearby = nearest_cached(lat, lon)
    if nearby is not None:
        return nearby[0], nearby[1], nearby[2], True
    _try_write_cache(city_name, lat, lon)
    return city_name, lat, lon, False


def geocode(city_name):
    """Return ``(lat, lon, from_cache)`` for a city name. See ``resolve``."""
    _, lat, lon, from_cache = resolve(city_name)
    return lat, lon, from_cache
