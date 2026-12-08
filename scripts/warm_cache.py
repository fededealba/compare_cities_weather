#!/usr/bin/env python3
"""Pre-generate ``weather_cache/`` entries so the deployed app makes no live
Open-Meteo calls for known cities.

Open-Meteo rate-limits bursts of multi-decade requests hard, and Vercel functions
share egress IPs with every other Vercel project, so live fetching from the app
is unreliable. Instead this script -- run locally, and daily by
``.github/workflows/warm-cache.yml`` from GitHub's runners -- fetches the data
ahead of time and commits it.

For each city it warms:
  * the current year (Jan 1 .. today): the two per-day series the comparison
    charts plot, extended every run -- yesterday's files are pruned;
  * the historical baseline range (2010-01-01 .. end of last full year), skipped
    when every file is already on disk; the superseded baseline is then pruned.

Usage:
  python scripts/warm_cache.py                      # city_cache.csv + cities.txt
  python scripts/warm_cache.py Tokyo "Cape Town, ZA"
  python scripts/warm_cache.py --current-year-only  # skip the historical pass
  python scripts/warm_cache.py --historical-budget 8 --historical-pause 600

Rate limits shape all of this. Open-Meteo bills a request by its size (roughly
one call per variable-group per 14 days of data), with free-tier caps per
minute, hour and day. So:
  * the current year is extended incrementally: only the last ``REFETCH_DAYS``
    are re-downloaded (recent days get filled in and revised), not Jan 1..today;
  * a historical baseline is ~17 years of daily + hourly data, hundreds of
    billed calls each. After New Year every city needs a new one, so the daily
    run adds a few per day (``--historical-budget``), paced apart
    (``--historical-pause``), and stops for the day on the first 429. The API
    serves the previous baseline until a city's new one exists.
"""
import argparse
import os
import sys
import time
from datetime import date, timedelta

import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from weatherlib import aggregate, cache, geocode  # noqa: E402
from weatherlib.openmeteo import (  # noqa: E402
    OpenMeteoError, OpenMeteoRateLimited, fetch_daily, fetch_hourly,
)
from weatherlib.service import BASELINE_KINDS  # noqa: E402

HISTORICAL_START = date(2010, 1, 1)
DEFAULT_CITIES = ['Paris', 'Madrid', 'Berlin']
CITIES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cities.txt')
SLEEP_BETWEEN_FETCHES = 3.0
SLEEP_BETWEEN_CITIES = 4.0
# When a city fails even after openmeteo's own retries, Open-Meteo has throttled
# this IP for a while. Wait it out once before giving up on the city.
COOLDOWN_SECONDS = 90.0
# Re-download this many trailing days of the current year on every run: the
# archive lags a few days behind and fills recent dates in after the fact.
REFETCH_DAYS = 10
# Don't bake last year into a permanent baseline until its final days have
# landed in the archive.
HISTORICAL_SETTLE_DAYS = 7

DAILY_KINDS = ['precip_daily', 'daytime_daily']
DAILY_PARSE = {'precip_daily': ['date'], 'daytime_daily': ['date']}


def _iso(d):
    return d.isoformat()


def warm_historical(city, lat, lon, start, end):
    """Fetch and write one settled range's summaries."""
    paths = {k: cache.get_cache_path(city, lat, lon, start, end, k) for k in BASELINE_KINDS}

    df = aggregate.process_daily_data(fetch_daily(lat, lon, _iso(start), _iso(end)))
    time.sleep(SLEEP_BETWEEN_FETCHES)
    hourly = fetch_hourly(lat, lon, _iso(start), _iso(end))
    # Write only once both fetches succeeded, so a half-written range never
    # looks complete to has_kinds().
    cache.write_cache(aggregate.aggregate_to_calendar_months(df), paths['monthly'])
    cache.write_cache(aggregate.compute_temperature_records(df), paths['records'])
    cache.write_cache(aggregate.build_precipitation_climatology(df), paths['precip_climatology'])
    cache.write_cache(aggregate.aggregate_daytime_to_calendar_months(hourly), paths['daytime'])
    cache.write_cache(
        aggregate.build_daytime_climatology(aggregate.aggregate_daytime_by_day(hourly)),
        paths['daytime_climatology'],
    )


def _keep_before(df, cutoff):
    if df is None or df.empty:
        return None
    kept = df[df['date'] < pd.Timestamp(cutoff)]
    return kept if not kept.empty else None


def _concat(old, new):
    frames = [f for f in (old, new) if f is not None and not f.empty]
    if not frames:
        return new
    return pd.concat(frames, ignore_index=True).sort_values('date').reset_index(drop=True)


def warm_current_year(city, lat, lon, today):
    """Write this year's ``precip_daily`` and ``daytime_daily`` for Jan 1..today.

    Those two are all the API reads for the current-year comparison charts.
    Extends the newest series already in ``recent/`` when there is one.
    """
    cy_start = date(today.year, 1, 1)
    prev_end = cache.latest_recent_end(city, lat, lon, cy_start, DAILY_KINDS)
    if prev_end == today:
        print(f"    {cy_start}..{today}: already cached")
        return

    fetch_start, prev = cy_start, None
    if prev_end is not None:
        prev = cache.read_kinds(city, lat, lon, cy_start, prev_end, DAILY_KINDS,
                                parse_dates=DAILY_PARSE)
    if prev is not None and all(not prev[k].empty for k in DAILY_KINDS):
        last = min(prev[k]['date'].max() for k in DAILY_KINDS).date()
        fetch_start = max(cy_start, last - timedelta(days=REFETCH_DAYS))

    daily = aggregate.process_daily_data(fetch_daily(lat, lon, _iso(fetch_start), _iso(today)))
    time.sleep(SLEEP_BETWEEN_FETCHES)
    hourly = fetch_hourly(lat, lon, _iso(fetch_start), _iso(today))

    old_precip = _keep_before(prev and prev['precip_daily'], fetch_start)
    new_precip = daily[['time', 'precipitation_sum']].rename(columns={'time': 'date'})
    precip = _concat(None if old_precip is None else old_precip[['date', 'precipitation_sum']],
                     new_precip)
    precip_daily = aggregate.build_accumulated_precipitation(precip.rename(columns={'date': 'time'}))

    daytime_daily = _concat(_keep_before(prev and prev['daytime_daily'], fetch_start),
                            aggregate.aggregate_daytime_by_day(hourly))

    cache.write_cache(precip_daily, cache.get_cache_path(city, lat, lon, cy_start, today, 'precip_daily'))
    cache.write_cache(daytime_daily, cache.get_cache_path(city, lat, lon, cy_start, today, 'daytime_daily'))
    cache.prune_superseded(city, lat, lon, cy_start, today)
    print(f"    {cy_start}..{today}: fetched {fetch_start}..{today}")


def _curated_names():
    if not os.path.exists(CITIES_FILE):
        return []
    names = []
    with open(CITIES_FILE) as handle:
        for line in handle:
            line = line.split('#', 1)[0].strip()
            if line:
                names.append(line)
    return names


def city_names(explicit):
    explicit = [name.strip() for name in explicit if name.strip()]
    if explicit:
        return explicit
    names = list(DEFAULT_CITIES)
    # Cities already resolved (from prior use or a past warm run) come first, so a
    # curated name that matches one reuses its coordinates and cache files.
    if os.path.exists(geocode.CITY_CACHE_FILE):
        names += [str(c) for c in pd.read_csv(geocode.CITY_CACHE_FILE)['city']]
    names += _curated_names()
    return list(dict.fromkeys(names))


def resolve_all(names, failures):
    """``[(cache_name, lat, lon)]``, one per distinct place.

    ``geocode.resolve`` maps aliases ('merida mexico', 'Merida, mexico') to one
    canonical name, which is what the API looks up -- warm only that one.
    """
    places = {}
    for name in names:
        try:
            cache_name, lat, lon, _ = geocode.resolve(name)
        except (geocode.GeocodeError, geocode.GeocodeUnavailable) as exc:
            print(f"{name}\n    geocode failed: {exc}")
            failures.append(name)
            continue
        places.setdefault((cache_name, lat, lon), None)
    return list(places)


def _with_one_retry(fn):
    try:
        fn()
    except OpenMeteoError as exc:
        print(f"    failed ({exc}); cooling down {COOLDOWN_SECONDS:.0f}s and retrying once")
        time.sleep(COOLDOWN_SECONDS)
        fn()


def current_year_pass(places, today, failures):
    if today <= date(today.year, 1, 1):
        return
    print("== current year")
    for city, lat, lon in places:
        print(city)
        try:
            _with_one_retry(lambda: warm_current_year(city, lat, lon, today))
        except OpenMeteoError as exc:
            print(f"    still failing: {exc}")
            failures.append(city)
        time.sleep(SLEEP_BETWEEN_CITIES)


def historical_pass(places, today, budget, pause, failures):
    hist_end = date(today.year - 1, 12, 31)
    if (today - hist_end).days <= HISTORICAL_SETTLE_DAYS:
        print(f"== historical: waiting until {hist_end + timedelta(days=HISTORICAL_SETTLE_DAYS + 1)}"
              f" for {hist_end.year}'s last days to settle in the archive")
        return
    print(f"== historical {HISTORICAL_START}..{hist_end}")
    fetched, deferred = 0, []
    for city, lat, lon in places:
        if cache.has_kinds(city, lat, lon, HISTORICAL_START, hist_end, BASELINE_KINDS):
            cache.prune_old_ranges(city, lat, lon, HISTORICAL_START, hist_end)
            continue
        if (budget is not None and fetched >= budget) or deferred:
            deferred.append(city)
            continue
        if fetched and pause:
            time.sleep(pause)
        print(city)
        try:
            warm_historical(city, lat, lon, HISTORICAL_START, hist_end)
        except OpenMeteoRateLimited as exc:
            # The hourly/daily quota is spent; anything more today just 429s too.
            print(f"    rate-limited ({exc}); stopping the historical pass for today")
            deferred.append(city)
            continue
        except OpenMeteoError as exc:
            print(f"    failed: {exc}")
            failures.append(city)
            continue
        cache.prune_old_ranges(city, lat, lon, HISTORICAL_START, hist_end)
        fetched += 1
        print("    wrote baseline")
    if deferred:
        print(f"\n{len(deferred)} baseline(s) left for a later run: {', '.join(deferred)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('cities', nargs='*', help='city names (default: city_cache.csv + cities.txt)')
    parser.add_argument('--current-year-only', action='store_true',
                        help='skip the historical baselines')
    parser.add_argument('--historical-budget', type=int, default=None, metavar='N',
                        help='fetch at most N missing baselines this run (default: all)')
    parser.add_argument('--historical-pause', type=float, default=0.0, metavar='SECONDS',
                        help='wait between baseline fetches, to stay under the hourly cap')
    args = parser.parse_args()

    today = date.today()
    failures = []
    cache.prune_stale_recent(today)
    places = resolve_all(city_names(args.cities), failures)

    current_year_pass(places, today, failures)
    if not args.current_year_only:
        historical_pass(places, today, args.historical_budget, args.historical_pause, failures)

    if failures:
        print(f"\n{len(failures)} city/cities failed: {', '.join(failures)}")
        sys.exit(1)
    print("\nDone.")


if __name__ == '__main__':
    main()
