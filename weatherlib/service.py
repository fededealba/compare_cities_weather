"""Orchestration: assemble everything the UI needs for one city into a JSON blob.

This mirrors the data-fetching flow that used to live in the body of ``app.py``:
monthly summaries + records, daytime stats merged onto the months, and the
"current year so far vs the baseline" series for the temperature and rainfall
comparison charts. A cache hit (committed ``weather_cache/`` file) skips the
Open-Meteo call; a miss fetches and reduces on the fly without persisting.
"""
from datetime import datetime, date

import pandas as pd

from . import aggregate, cache
from .openmeteo import fetch_daily, fetch_hourly, OpenMeteoError

# Every kind a settled (pre-this-year) range needs to be served from disk.
BASELINE_KINDS = ['monthly', 'records', 'precip_climatology', 'daytime', 'daytime_climatology']

# How far behind today a warmed current-year series may be and still be served.
MAX_RECENT_LAG_DAYS = 3


def _iso(value):
    return cache.as_date(value).isoformat()


def _round(value, ndigits=2):
    if value is None or pd.isna(value):
        return None
    return round(float(value), ndigits)


def _monthly_records(df):
    """DataFrame -> list of dicts, with NaN as null and month strings preserved."""
    if df is None or df.empty:
        return []
    out = []
    for _, row in df.iterrows():
        item = {}
        for col, val in row.items():
            if isinstance(val, float) and pd.isna(val):
                item[col] = None
            elif isinstance(val, (pd.Timestamp, datetime, date)):
                item[col] = pd.Timestamp(val).strftime('%Y-%m-%d')
            elif hasattr(val, 'item'):
                item[col] = val.item()
            else:
                item[col] = val
        out.append(item)
    return out


def _daily_series(df, value_col, out_key):
    if df is None or df.empty:
        return None
    return [
        {'date': pd.Timestamp(d).strftime('%Y-%m-%d'), out_key: _round(v)}
        for d, v in zip(df['date'], df[value_col])
    ]


def _doy_series(df, value_col):
    if df is None or df.empty:
        return None
    return [
        {'m': int(m), 'd': int(dd), 'avg': _round(v)}
        for m, dd, v in zip(df['month'], df['day'], df[value_col])
    ]


class _CityFetcher:
    """Per-request cache so an identical date range is only fetched/read once.

    The baseline climatology range and the main plotted range are usually the
    same call; without this that would be two fetches of the same 15 years.
    """

    def __init__(self, city, lat, lon, cache_name=None):
        self.city = city
        self.cache_name = cache_name or city
        self.lat = lat
        self.lon = lon
        self._summaries = {}
        self._daytime = {}

    def summaries(self, start, end):
        key = (_iso(start), _iso(end))
        if key not in self._summaries:
            self._summaries[key] = self._load_summaries(start, end)
        return self._summaries[key]

    def daytime(self, start, end):
        key = (_iso(start), _iso(end))
        if key not in self._daytime:
            self._daytime[key] = self._load_daytime(start, end)
        return self._daytime[key]

    def _recent_daily(self, start, end, kind):
        """The newest warmed current-year series, if it is recent enough.

        The warm-cache job lands hours into the day (GitHub often starts it
        late), so a file ending exactly today usually does not exist yet. A
        series a few days short beats re-downloading the whole year live.
        """
        newest = cache.latest_recent_end(self.cache_name, self.lat, self.lon, start, [kind])
        if newest is None or (end - newest).days > MAX_RECENT_LAG_DAYS:
            return None
        cached = cache.read_kinds(self.cache_name, self.lat, self.lon, start, newest,
                                  [kind], parse_dates={kind: ['date']})
        return None if cached is None else cached[kind]

    def precip_daily(self, start, end):
        """This year's running rainfall total, one row per date."""
        cached = self._recent_daily(start, end, 'precip_daily')
        return cached if cached is not None else self.summaries(start, end)['precip_daily']

    def daytime_daily(self, start, end):
        """This year's daytime mean temperature, one row per date."""
        cached = self._recent_daily(start, end, 'daytime_daily')
        return cached if cached is not None else self.daytime(start, end)['daily']

    def _load_summaries(self, start, end):
        volatile = cache.is_volatile_range(end)
        # For volatile ranges the per-day accumulation is what the chart plots, so
        # it has to be part of the cached set or we fall through to a live fetch.
        kinds = ['monthly', 'records', 'precip_climatology']
        if volatile:
            kinds.append('precip_daily')
        cached = cache.read_kinds(
            self.cache_name, self.lat, self.lon, start, end, kinds,
            parse_dates={'precip_daily': ['date']},
        )
        if cached is not None:
            return {
                'monthly': cached['monthly'],
                'records': cached['records'],
                'precip_climatology': cached['precip_climatology'],
                'precip_daily': cached.get('precip_daily'),
            }
        data = fetch_daily(self.lat, self.lon, _iso(start), _iso(end))
        df = aggregate.process_daily_data(data)
        return {
            'monthly': aggregate.aggregate_to_calendar_months(df),
            'records': aggregate.compute_temperature_records(df),
            'precip_climatology': aggregate.build_precipitation_climatology(df),
            'precip_daily': aggregate.build_accumulated_precipitation(df) if volatile else None,
        }

    def _load_daytime(self, start, end):
        volatile = cache.is_volatile_range(end)
        kinds = ['daytime', 'daytime_climatology']
        if volatile:
            kinds.append('daytime_daily')
        cached = cache.read_kinds(
            self.cache_name, self.lat, self.lon, start, end, kinds,
            parse_dates={'daytime_daily': ['date']},
        )
        if cached is not None:
            return {
                'daytime': cached['daytime'],
                'climatology': cached['daytime_climatology'],
                'daily': cached.get('daytime_daily'),
            }
        data = fetch_hourly(self.lat, self.lon, _iso(start), _iso(end))
        daytime_stats = aggregate.aggregate_daytime_to_calendar_months(data)
        if daytime_stats.empty:
            raise OpenMeteoError(f"No daylight hours found for {self.city} in this period.")
        daytime_daily = aggregate.aggregate_daytime_by_day(data)
        climatology = aggregate.build_daytime_climatology(daytime_daily)
        return {
            'daytime': daytime_stats,
            'climatology': climatology,
            'daily': daytime_daily if volatile else None,
        }


def _settled_end(cache_name, lat, lon, start, end, today):
    """Swap last year's Dec 31 for the year before's while the new one is warmed.

    After New Year the warm-cache job adds the extra year to every city's
    baseline a few cities per day (Open-Meteo's free tier cannot take them all
    at once). Until a city's turn comes, the default range would be a live
    multi-decade fetch from Vercel, which Open-Meteo usually rate-limits, so
    serve the previous baseline instead. Returns ``(end, note_or_None)``.
    """
    end = cache.as_date(end)
    last_year_end = date(today.year - 1, 12, 31)
    previous_end = date(today.year - 2, 12, 31)
    if (end != last_year_end
            or cache.has_kinds(cache_name, lat, lon, start, end, BASELINE_KINDS)
            or previous_end <= cache.as_date(start)
            or not cache.has_kinds(cache_name, lat, lon, start, previous_end, BASELINE_KINDS)):
        return end, None
    note = (f"{end.year} data for this city is still being added; "
            f"showing {cache.as_date(start).year}-{previous_end.year} for now.")
    return previous_end, note


def build_city_payload(city, lat, lon, start, end, cache_name=None):
    """Return the full JSON-serialisable payload for a single city.

    ``city`` is the name shown to the user; ``cache_name`` (default ``city``) is
    the canonical name cache files are keyed by -- see ``geocode.resolve``.

    Raises OpenMeteoError only when the core monthly/records data cannot be
    obtained; softer failures (daytime series, current-year comparison) are
    collected in ``warnings`` and the corresponding fields come back null.
    """
    fetcher = _CityFetcher(city, lat, lon, cache_name)
    warnings = []

    end, note = _settled_end(fetcher.cache_name, lat, lon, start, end, datetime.today().date())
    if note:
        warnings.append(note)

    core = fetcher.summaries(start, end)
    monthly = core['monthly']
    if monthly is None or monthly.empty:
        raise OpenMeteoError(f"No data available for {city} in this period.")

    try:
        daytime = fetcher.daytime(start, end)
        monthly = monthly.merge(
            daytime['daytime'].drop(columns=['time']), on='calendar_month', how='left',
        )
    except OpenMeteoError as exc:
        warnings.append(str(exc))

    today = datetime.today().date()
    current_year = today.year
    cy_start = date(current_year, 1, 1)
    cy_end = today
    baseline_end = min(cache.as_date(end), date(current_year - 1, 12, 31))
    baseline_label = f"{cache.as_date(start).year}-{baseline_end.year}"
    has_baseline_range = baseline_end > cache.as_date(start)

    current = {
        'year': current_year,
        'baselineLabel': baseline_label,
        'hasBaselineRange': has_baseline_range,
        'daytimeThisYear': None,
        'daytimeClimatology': None,
        'precipThisYear': None,
        'precipClimatology': None,
    }

    if cy_end > cy_start:
        try:
            current['daytimeThisYear'] = _daily_series(
                fetcher.daytime_daily(cy_start, cy_end), 'daytime_temperature', 't',
            )
        except OpenMeteoError as exc:
            warnings.append(str(exc))

        try:
            current['precipThisYear'] = _daily_series(
                fetcher.precip_daily(cy_start, cy_end), 'accumulated_precipitation', 'acc',
            )
        except OpenMeteoError as exc:
            warnings.append(str(exc))

        if has_baseline_range:
            try:
                baseline = fetcher.daytime(start, baseline_end)
                current['daytimeClimatology'] = _doy_series(
                    baseline['climatology'], 'avg_daytime_temperature',
                )
            except OpenMeteoError as exc:
                warnings.append(str(exc))

            try:
                baseline_sum = fetcher.summaries(start, baseline_end)
                current['precipClimatology'] = _doy_series(
                    baseline_sum['precip_climatology'], 'avg_accumulated_precipitation',
                )
            except OpenMeteoError as exc:
                warnings.append(str(exc))

    records_df = core['records']
    records = _monthly_records(records_df)

    return {
        'city': city,
        'lat': lat,
        'lon': lon,
        'range': {'start': _iso(start), 'end': _iso(end)},
        'monthly': _monthly_records(monthly),
        'records': records[0] if records else None,
        'currentYear': current,
        'warnings': warnings,
    }
