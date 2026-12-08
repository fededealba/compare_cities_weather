"""Read-only access to the committed ``weather_cache/`` summaries.

The original app both read and wrote this directory. On Vercel the deployment
filesystem is read-only, so this module only reads: a cache hit skips the
Open-Meteo call, a miss just means we fetch and reduce on the fly (without
persisting). Filenames match what ``app.py`` writes, so the committed CSVs are
picked up unchanged.
"""
import os
import re
from datetime import date, datetime

import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEATHER_CACHE_DIR = os.path.join(_ROOT, 'weather_cache')
VOLATILE_CACHE_DIR = os.path.join(WEATHER_CACHE_DIR, 'recent')

# ``<slug>_<start>_<end>_<kind>.csv``
_RANGE_RE = re.compile(r'_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})_[a-z_]+\.csv$')


def as_date(value):
    """Accept either a date or a datetime and return a date."""
    return value.date() if isinstance(value, datetime) else value


def is_volatile_range(end):
    """True for ranges reaching into the current year, whose data still changes.

    These live in ``recent/`` and are rewritten daily by the warm-cache job.
    Anything ending before Jan 1 is settled and lives in ``weather_cache/``
    proper. Keying this on the calendar year (rather than "within N days of
    today") matters at New Year: last year's Dec 31 baseline must land in the
    permanent directory as soon as it is written, not in ``recent/`` for a week.
    """
    return as_date(end) >= date(datetime.today().year, 1, 1)


def get_cache_slug(city_name, lat, lon):
    """The coordinates are part of the key, not just the name: sanitizing drops
    punctuation and accents, so two different places can share a slug.
    """
    safe_city_name = "".join(c for c in city_name.lower() if c.isalnum() or c in (' ', '_')).replace(' ', '_')
    return f'{safe_city_name}_{lat:.4f}_{lon:.4f}'


def get_cache_path(city_name, lat, lon, start, end, kind):
    """Build the cache file path for one city / date range / kind of data."""
    directory = VOLATILE_CACHE_DIR if is_volatile_range(end) else WEATHER_CACHE_DIR
    cache_key = f'{get_cache_slug(city_name, lat, lon)}_{as_date(start):%Y-%m-%d}_{as_date(end):%Y-%m-%d}'
    return os.path.join(directory, f'{cache_key}_{kind}.csv')


def write_cache(df, path, decimals=2):
    """Write one summary DataFrame to ``path``. Used by ``scripts/warm_cache.py``.

    Cached numbers are display-grade, so full float precision is just bloat --
    round the float columns (rounding a datetime column would only warn).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rounded = df.copy()
    float_columns = rounded.select_dtypes(include='float').columns
    rounded[float_columns] = rounded[float_columns].round(decimals)
    rounded.to_csv(path, index=False)


def prune_superseded(city_name, lat, lon, start, keep_end):
    """Drop earlier 'up to today' files for the same city and start date.

    Without this the volatile directory gains a fresh set of files every day,
    each strictly superseded by the next.
    """
    if not os.path.isdir(VOLATILE_CACHE_DIR):
        return
    prefix = f'{get_cache_slug(city_name, lat, lon)}_{as_date(start):%Y-%m-%d}_'
    keep_prefix = f'{prefix}{as_date(keep_end):%Y-%m-%d}_'
    for name in os.listdir(VOLATILE_CACHE_DIR):
        if name.startswith(prefix) and not name.startswith(keep_prefix):
            try:
                os.remove(os.path.join(VOLATILE_CACHE_DIR, name))
            except OSError:
                pass


def has_kinds(city_name, lat, lon, start, end, kinds):
    """True if every requested kind is on disk for this range."""
    return all(
        os.path.exists(get_cache_path(city_name, lat, lon, start, end, kind))
        for kind in kinds
    )


def prune_old_ranges(city_name, lat, lon, start, keep_end):
    """Drop settled files for the same city and start date but an older end.

    After New Year the warm-cache job writes a baseline ending one year later;
    the previous one is kept only until then (the API falls back to it).
    """
    prefix = f'{get_cache_slug(city_name, lat, lon)}_{as_date(start):%Y-%m-%d}_'
    keep_prefix = f'{prefix}{as_date(keep_end):%Y-%m-%d}_'
    for name in os.listdir(WEATHER_CACHE_DIR):
        match = _RANGE_RE.search(name)
        if (name.startswith(prefix) and not name.startswith(keep_prefix)
                and match and match.group(2) < f'{as_date(keep_end):%Y-%m-%d}'):
            os.remove(os.path.join(WEATHER_CACHE_DIR, name))


def prune_stale_recent(today=None):
    """Drop ``recent/`` files from earlier years.

    Once the year turns they are neither volatile (so the API never looks for
    them there) nor rewritten by the warm-cache job.
    """
    if not os.path.isdir(VOLATILE_CACHE_DIR):
        return
    year_start = f'{(today or date.today()).year}-01-01'
    for name in os.listdir(VOLATILE_CACHE_DIR):
        match = _RANGE_RE.search(name)
        if match and match.group(2) < year_start:
            os.remove(os.path.join(VOLATILE_CACHE_DIR, name))


def latest_recent_end(city_name, lat, lon, start, kinds):
    """The newest end date for which ``recent/`` holds every kind, or None.

    Lets the warm-cache job extend yesterday's current-year series instead of
    re-downloading the whole year every day.
    """
    if not os.path.isdir(VOLATILE_CACHE_DIR):
        return None
    prefix = f'{get_cache_slug(city_name, lat, lon)}_{as_date(start):%Y-%m-%d}_'
    ends = set()
    for name in os.listdir(VOLATILE_CACHE_DIR):
        match = _RANGE_RE.search(name)
        if name.startswith(prefix) and match:
            ends.add(match.group(2))
    for end in sorted(ends, reverse=True):
        end_date = datetime.strptime(end, '%Y-%m-%d').date()
        if all(os.path.exists(os.path.join(
                VOLATILE_CACHE_DIR, f'{prefix}{end}_{kind}.csv')) for kind in kinds):
            return end_date
    return None


def read_kinds(city_name, lat, lon, start, end, kinds, parse_dates=None):
    """Return ``{kind: DataFrame}`` if every requested kind is on disk, else None.

    Volatile (near-today) ranges are read too when a file exists: the warm-cache
    job (``scripts/warm_cache.py``, run daily by CI) keeps them fresh, and serving
    a few hours stale beats a burst of Open-Meteo calls that get rate-limited.
    A miss just falls through to a live fetch as before.
    """
    paths = {kind: get_cache_path(city_name, lat, lon, start, end, kind) for kind in kinds}
    if not all(os.path.exists(path) for path in paths.values()):
        return None
    parse_dates = parse_dates or {}
    try:
        return {
            kind: pd.read_csv(path, parse_dates=parse_dates.get(kind))
            for kind, path in paths.items()
        }
    except (OSError, ValueError, pd.errors.ParserError):
        return None
