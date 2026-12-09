"""Shared dataset catalog: turn a DATA request into one frame in the interface shape and cache it.

A frame has a UTC DatetimeIndex (ascending) and (symbol, field) columns. It is stored as gzipped CSV
in private Blob under platform/datasets/<sha of request>.csv.gz. Requests are normalized before
hashing, so two strategies asking for the same data share one pull.

Loaders run here, in the API, with network access. Member code never runs here; the sandbox gets
only the finished frames.
"""
import gzip
import hashlib
import io
import json
import math
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
import pandas as pd
import requests
from studio import db
from studio.db import Jsonb

UA = {'User-Agent': 'Mozilla/5.0 (compatible; tamid-quant/1.0)'}
MAX_ROWS = 250_000
MAX_SYMBOLS = 40
LIVE = ('yahoo', 'kalshi', 'coinbase', 'fred', 'polymarket', 'upload', 'calendar')
UNAVAILABLE = {'options': 'Option chains need a licensed data vendor; none is connected yet'}
STALE_AFTER = timedelta(hours=12)
ROOT = Path(__file__).resolve().parents[1]


class DataError(ValueError):
    pass


# ---------------------------------------------------------------- requests
def normalize(item):
    """The parts of a DATA entry that decide what data comes back (name/description/tradable do not)."""
    symbols = list(dict.fromkeys(str(s).strip() for s in (item.get('symbols') or []) if str(s).strip()))
    fields = sorted(dict.fromkeys(str(f).strip().lower() for f in (item.get('fields') or []) if str(f).strip()))
    req = {'source': str(item.get('source') or '').strip().lower(), 'symbols': sorted(symbols), 'fields': fields,
           'frequency': str(item.get('frequency') or '1d'), 'start': item.get('start'), 'end': item.get('end')}
    if req['source'] not in LIVE and req['source'] not in UNAVAILABLE:
        raise DataError(f"Unknown source {req['source']!r}")
    if not req['symbols'] or len(req['symbols']) > MAX_SYMBOLS:
        raise DataError(f'Give 1 to {MAX_SYMBOLS} symbols')
    if not req['fields']:
        raise DataError('Give at least one field')
    for key in ('start', 'end'):
        v = req[key]
        if v is not None and not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(v)):
            raise DataError(f'{key} must be YYYY-MM-DD')
    if not req['start']:
        raise DataError('start is required')
    if req['end'] and req['end'] < req['start']:
        raise DataError('end is before start')
    return req


def sha(req):
    return hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()


def label(req):
    syms = ' '.join(req['symbols'][:4]) + (f" +{len(req['symbols']) - 4}" if len(req['symbols']) > 4 else '')
    return f"{syms} · {', '.join(req['fields'])} · {req['frequency']}"


def _ts(day, end=False):
    d = datetime.fromisoformat(day).replace(tzinfo=timezone.utc) if day else datetime.now(timezone.utc)
    return int((d + timedelta(days=1) if end and day else d).timestamp())


def _pick(frames, fields, available, source):
    missing = sorted(set(fields) - set(available))
    if missing:
        raise DataError(f"{source} has no field {', '.join(missing)}; available: {', '.join(sorted(available))}")
    out = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    out = out.loc[:, [c for c in out.columns if c[1] in fields]]
    return out


def _daily(index):
    return pd.DatetimeIndex(index).tz_convert('UTC').normalize()


# ---------------------------------------------------------------- loaders
YAHOO_INTERVAL = {'1m': '1m', '5m': '5m', '1h': '60m', '1d': '1d', '1w': '1wk', '1mo': '1mo'}


def yahoo(req):
    if req['frequency'] not in YAHOO_INTERVAL:
        raise DataError('Yahoo has 1m, 5m, 1h, 1d, 1w and 1mo bars')
    frames, avail = [], {'open', 'high', 'low', 'close', 'volume', 'adj_close'}
    for s in req['symbols']:
        r = requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{quote(s)}', headers=UA, timeout=25,
                         params={'period1': _ts(req['start']), 'period2': _ts(req['end'], True),
                                 'interval': YAHOO_INTERVAL[req['frequency']], 'events': 'div,splits',
                                 'includeAdjustedClose': 'true'})
        try:
            chart = r.json()['chart']
        except Exception:
            raise DataError(f'Yahoo returned {r.status_code} for {s}')
        if chart.get('error') or not chart.get('result'):
            raise DataError(f"Yahoo: {s}: {(chart.get('error') or {}).get('description') or 'no data'}")
        res = chart['result'][0]
        stamps = res.get('timestamp') or []
        if not stamps:
            raise DataError(f'Yahoo has no bars for {s} in this window')
        q = res['indicators']['quote'][0]
        cols = {f: q.get(f) for f in ('open', 'high', 'low', 'close', 'volume')}
        cols['adj_close'] = (res['indicators'].get('adjclose') or [{}])[0].get('adjclose') or q.get('close')
        idx = pd.to_datetime(stamps, unit='s', utc=True)
        if req['frequency'] in ('1d', '1w', '1mo'):
            idx = _daily(idx)
        df = pd.DataFrame(cols, index=idx)
        df = df[~df.index.duplicated(keep='last')]
        df.columns = pd.MultiIndex.from_product([[s], df.columns])
        frames.append(df)
    return _pick(frames, req['fields'], avail, 'Yahoo')


COINBASE_GRAN = {'1m': 60, '5m': 300, '1h': 3600, '1d': 86400}


def coinbase(req):
    if req['frequency'] not in COINBASE_GRAN:
        raise DataError('Coinbase has 1m, 5m, 1h and 1d candles')
    g = COINBASE_GRAN[req['frequency']]
    start, end = _ts(req['start']), min(_ts(req['end'], True), int(time.time()))
    if (end - start) / g > MAX_ROWS:
        raise DataError('Too many candles; shorten the window or use a coarser frequency')
    frames = []
    for s in req['symbols']:
        rows, t, calls = [], start, 0
        while t < end:
            stop = min(end, t + 300 * g)
            for attempt in range(4):
                r = requests.get(f'https://api.exchange.coinbase.com/products/{quote(s)}/candles', headers=UA, timeout=20,
                                 params={'granularity': g, 'start': datetime.fromtimestamp(t, timezone.utc).isoformat(),
                                         'end': datetime.fromtimestamp(stop, timezone.utc).isoformat()})
                if r.status_code == 429:
                    time.sleep(1 + attempt)
                    continue
                break
            if r.status_code == 404:
                raise DataError(f'Coinbase has no product {s}; use pairs like BTC-USD')
            if not r.ok:
                raise DataError(f'Coinbase returned {r.status_code} for {s}')
            rows += r.json()
            t, calls = stop, calls + 1
            if calls % 8 == 0:
                time.sleep(0.4)
        if not rows:
            raise DataError(f'Coinbase has no candles for {s} in this window')
        df = pd.DataFrame(rows, columns=['time', 'low', 'high', 'open', 'close', 'volume']).drop_duplicates('time')
        df.index = pd.to_datetime(df.pop('time'), unit='s', utc=True)
        df = df.sort_index()
        df.columns = pd.MultiIndex.from_product([[s], df.columns])
        frames.append(df)
    return _pick(frames, req['fields'], {'open', 'high', 'low', 'close', 'volume'}, 'Coinbase')


def fred(req):
    frames = []
    for s in req['symbols']:
        # FRED's edge refuses browser-like user agents from cloud addresses; the library default passes.
        r = requests.get('https://fred.stlouisfed.org/graph/fredgraph.csv', timeout=25,
                         params={'id': s, 'cosd': req['start'], 'coed': req['end'] or date.today().isoformat()})
        if not r.ok or not r.text.lower().startswith(('observation_date', 'date')):
            raise DataError(f'FRED has no series {s}')
        df = pd.read_csv(io.StringIO(r.text), na_values=['.'])
        df.index = pd.to_datetime(df.iloc[:, 0], utc=True)
        df = df.iloc[:, 1:].rename(columns=lambda _: 'value').astype(float)
        df.columns = pd.MultiIndex.from_product([[s], ['value']])
        frames.append(df)
    fields = ['value' if f in ('close', 'value') else f for f in req['fields']]
    return _pick(frames, fields, {'value'}, 'FRED')


KALSHI_PERIOD = {'1m': 1, '1h': 60, '1d': 1440}


def kalshi(req):
    from shared import kalshi as k
    if req['frequency'] not in KALSHI_PERIOD:
        raise DataError('Kalshi has 1m, 1h and 1d candles')
    period = KALSHI_PERIOD[req['frequency']]
    start, end = _ts(req['start']), min(_ts(req['end'], True), int(time.time()))
    step = period * 60 * 4000
    avail = {'yes_bid', 'yes_ask', 'price', 'volume', 'open_interest', 'close'}
    frames = []
    for s in req['symbols']:
        if '-' not in s:
            raise DataError(f'Kalshi symbols are market tickers such as KXBTCD-25DEC0917-T90999.99, not {s}')
        candles, t = [], start
        while t < end:
            stop = min(end, t + step)
            d = k.get('/markets/candlesticks', {'market_tickers': s, 'start_ts': t, 'end_ts': stop,
                                                'period_interval': period}, 3600) or {}
            got = next((m.get('candlesticks') or [] for m in d.get('markets', []) if m.get('market_ticker') == s), [])
            hist = False
            if not got:
                d = k.get(f'/historical/markets/{s}/candlesticks', {'start_ts': t, 'end_ts': stop,
                                                                     'period_interval': period}, 86400) or {}
                got, hist = d.get('candlesticks') or [], True
            candles += [(c, hist) for c in got]
            t = stop
        if not candles:
            if k.get(f'/markets/{s}', ttl=3600) is None:
                raise DataError(f'Kalshi has no market {s}')
            raise DataError(f'Kalshi has no candles for {s} in this window')

        def px(c, key, hist):
            v = c.get(key) or {}
            for name in ('close_dollars', 'close'):
                if v.get(name) not in (None, ''):
                    x = float(v[name])
                    return x if name.endswith('dollars') or hist else x / 100
            return None
        rows = [{'ts': c['end_period_ts'], 'yes_bid': px(c, 'yes_bid', h), 'yes_ask': px(c, 'yes_ask', h),
                 'price': px(c, 'price', h), 'volume': float(c.get('volume_fp') or c.get('volume') or 0),
                 'open_interest': float(c.get('open_interest_fp') or c.get('open_interest') or 0)} for c, h in candles]
        df = pd.DataFrame(rows).drop_duplicates('ts', keep='last')
        df.index = pd.to_datetime(df.pop('ts'), unit='s', utc=True)
        df['close'] = df['price'].fillna((df['yes_bid'] + df['yes_ask']) / 2)
        df = df.sort_index()
        df.columns = pd.MultiIndex.from_product([[s], df.columns])
        frames.append(df)
    return _pick(frames, req['fields'], avail, 'Kalshi')


POLY_FIDELITY = {'1m': 1, '5m': 5, '1h': 60, '1d': 1440}


def polymarket(req):
    if req['frequency'] not in POLY_FIDELITY:
        raise DataError('Polymarket has 1m, 5m, 1h and 1d prices')
    start, end = _ts(req['start']), min(_ts(req['end'], True), int(time.time()))
    chunk = 86400 * 14  # the CLOB refuses windows longer than about 15 days
    if req['frequency'] != '1d' and (end - start) / chunk > 60:
        raise DataError('Intraday Polymarket history is limited to about two years; move start later')
    frames = []
    for s in req['symbols']:
        token = s
        if not s.isdigit():
            found = []
            for closed in (None, 'true'):  # the market list leaves out closed markets unless asked
                r = requests.get('https://gamma-api.polymarket.com/markets', params={'slug': s, 'closed': closed},
                                 headers=UA, timeout=20)
                found = r.json() if r.ok else []
                if found:
                    break
            if not found:
                raise DataError(f'Polymarket has no market {s}; use a market slug or a CLOB token id')
            token = json.loads(found[0]['clobTokenIds'])[0]
        # Daily history comes in one call; finer history in windows of at most 14 days.
        windows = [{'interval': 'max'}] if req['frequency'] == '1d' else \
            [{'startTs': t, 'endTs': min(end, t + chunk)} for t in range(start, end, chunk)]
        points = []
        for window in windows:
            r = requests.get('https://clob.polymarket.com/prices-history', headers=UA, timeout=25,
                             params={'market': token, 'fidelity': POLY_FIDELITY[req['frequency']], **window})
            if not r.ok:
                raise DataError(f'Polymarket returned {r.status_code} for {s}')
            points += [p for p in r.json().get('history') or [] if start <= p['t'] < end]
        if not points:
            raise DataError(f'Polymarket has no prices for {s} in this window')
        df = pd.DataFrame(points).drop_duplicates('t', keep='last')
        df.index = pd.to_datetime(df.pop('t'), unit='s', utc=True)
        df = df.rename(columns={'p': 'price'}).sort_index()
        if req['frequency'] == '1d':
            df.index = _daily(df.index)
            df = df[~df.index.duplicated(keep='last')]
        df['close'] = df['price']
        df.columns = pd.MultiIndex.from_product([[s], df.columns])
        frames.append(df)
    return _pick(frames, req['fields'], {'price', 'close'}, 'Polymarket')


TIME_COLS = ('ts', 'timestamp', 'datetime', 'date', 'day', 'time', 'expiry')


def table(ident):
    """A lab table or a lab upload as a DataFrame, plus its name."""
    if ident in LAB:
        meta = LAB[ident]
        from strategies.kalshi_tail.results import frame
        return frame(ROOT / meta['path']), meta['name']
    if not re.fullmatch(r'[a-f0-9]{32}', ident):
        raise DataError(f'{ident} is not an upload id or a lab table')
    from shared import storage
    meta = storage.load(f'uploads/{ident}/metadata.json')
    if meta is None:
        raise DataError(f'No upload {ident}')
    return pd.read_csv(io.BytesIO(storage.read(f'uploads/{ident}/data.csv'))), meta.get('name') or ident


def upload(req):
    frames, avail = [], set()
    for ident in req['symbols']:
        df, _ = table(ident)
        tcol = next((c for c in TIME_COLS if c in df.columns), None)
        if tcol is None:
            raise DataError(f'{ident} has no time column ({", ".join(TIME_COLS)})')
        df.index = pd.to_datetime(df.pop(tcol), utc=True, format='mixed')
        key = next((c for c in ('symbol', 'ticker', 'market') if c in df.columns), None)
        numeric = df.select_dtypes('number')
        avail |= set(numeric.columns)
        if key:
            wide = numeric.assign(_k=df[key].astype(str)).reset_index().pivot_table(
                index=df.index.name or 'index', columns='_k', aggfunc='last')
            wide.columns = wide.columns.swaplevel(0, 1)
            wide.index = pd.DatetimeIndex(wide.index)
            frames.append(wide)
        else:
            numeric = numeric[~numeric.index.duplicated(keep='last')]
            numeric.columns = pd.MultiIndex.from_product([[ident], numeric.columns])
            frames.append(numeric)
    out = _pick(frames, req['fields'], avail, 'This upload')
    lo = pd.Timestamp(req['start'], tz='UTC')
    out = out[out.index >= lo]
    if req['end']:
        out = out[out.index < pd.Timestamp(req['end'], tz='UTC') + pd.Timedelta(days=1)]
    return out


LOADERS = {'yahoo': yahoo, 'coinbase': coinbase, 'fred': fred, 'kalshi': kalshi, 'polymarket': polymarket,
           'upload': upload, 'calendar': upload}


def load(req):
    if req['source'] in UNAVAILABLE:
        raise DataError(UNAVAILABLE[req['source']])
    df = LOADERS[req['source']](req)
    if df.empty:
        raise DataError('No rows in this window')
    df = df.sort_index()
    df = df[~df.index.duplicated(keep='last')]
    df.index.name = 'ts'
    df.columns = df.columns.set_names(['symbol', 'field'])
    if len(df) > MAX_ROWS:
        raise DataError(f'{len(df):,} rows is more than the {MAX_ROWS:,} row limit; shorten the window')
    return df


# ---------------------------------------------------------------- storage
def encode(df):
    return gzip.compress(df.to_csv(date_format='%Y-%m-%dT%H:%M:%S%z').encode(), 6)


def decode(raw):
    df = pd.read_csv(io.BytesIO(gzip.decompress(raw)), header=[0, 1], index_col=0)
    df.index = pd.to_datetime(df.index, utc=True, format='ISO8601')
    df.columns = df.columns.set_names(['symbol', 'field'])
    return df


def read_frame(row):
    from shared import storage
    return storage.read(row['blob_path'])


# ---------------------------------------------------------------- catalog rows
FIELDS = ('id, name, request, request_sha, source, symbols, fields, frequency, rows, first_at, last_at, '
          'bytes, status, error, pulled_at, pulled_by, created_at')


def out(row):
    if row is None:
        return None
    return {k: (str(v) if k in ('id', 'pulled_by') and v is not None else v.isoformat() if hasattr(v, 'isoformat') else v)
            for k, v in row.items() if k not in ('blob_path',)}


def stale(row):
    return (row['request'].get('end') is None and row['status'] == 'ready' and row['pulled_at'] is not None
            and datetime.now(timezone.utc) - row['pulled_at'] > STALE_AFTER)


def pull(item, member_id, refresh=False):
    """Make sure the data for one DATA entry is in the catalog. Returns the dataset row (any status)."""
    req = normalize(item)
    key = sha(req)
    row = db.one(f'select {FIELDS}, blob_path from datasets where request_sha = %s', (key,))
    if row and row['status'] == 'ready' and not refresh and not stale(row):
        return row
    if row and row['status'] == 'pulling' and row['pulled_at'] and \
            datetime.now(timezone.utc) - row['pulled_at'] < timedelta(minutes=5):
        return row
    status = 'unavailable' if req['source'] in UNAVAILABLE else 'pulling'
    row = db.one(f"""insert into datasets (name, request, request_sha, source, symbols, fields, frequency, status,
                     error, pulled_at, pulled_by) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, now(), %s)
                     on conflict (request_sha) do update set status = excluded.status, error = excluded.error,
                     pulled_at = now(), pulled_by = excluded.pulled_by
                     returning {FIELDS}, blob_path""",
                 (label(req), Jsonb(req), key, req['source'], req['symbols'], req['fields'], req['frequency'], status,
                  UNAVAILABLE.get(req['source']), member_id))
    if status == 'unavailable':
        return row
    started = time.time()
    try:
        df = load(req)
        raw = encode(df)
        from shared import storage
        path = f'platform/datasets/{key}.csv.gz'
        storage.put(path, raw, content_type='application/gzip')
        row = db.one(f"""update datasets set status = 'ready', error = null, rows = %s, first_at = %s, last_at = %s,
                         bytes = %s, blob_path = %s, pull_ms = %s, pulled_at = now() where id = %s
                         returning {FIELDS}, blob_path""",
                     (len(df), df.index[0].to_pydatetime(), df.index[-1].to_pydatetime(), len(raw), path,
                      int((time.time() - started) * 1000), row['id']))
    except Exception as e:  # noqa: BLE001 - every loader problem is shown on the dataset row
        message = str(e) if isinstance(e, DataError) else f'{type(e).__name__}: {str(e)[:300]}'
        keep_ready = row.get('blob_path') is not None and refresh
        row = db.one(f"""update datasets set status = %s, error = %s, pulled_at = now() where id = %s
                         returning {FIELDS}, blob_path""",
                     ('ready' if keep_ready else 'failed', message[:600], row['id']))
    return row


def find(item):
    try:
        req = normalize(item)
    except DataError:
        return None
    return db.one(f'select {FIELDS}, blob_path from datasets where request_sha = %s', (sha(req),))


def sample(df, n=8):
    flat = df.copy()
    flat.columns = [f'{s}.{f}' for s, f in flat.columns]
    head = flat.head(n).reset_index()
    tail = flat.tail(n).reset_index()
    to_rows = lambda d: json.loads(d.to_json(orient='split', date_format='iso'))
    series = {}
    for col in flat.columns[:4]:
        s = flat[col].dropna()
        step = max(1, math.ceil(len(s) / 240))
        series[col] = [[i.isoformat(), None if pd.isna(v) else float(v)] for i, v in s.iloc[::step].items()]
    return {'columns': ['ts'] + list(flat.columns), 'head': to_rows(head)['data'], 'tail': to_rows(tail)['data'],
            'series': series}


# ---------------------------------------------------------------- the existing Kalshi lab data
LAB = {
    'lab-btc-observations': {'name': 'Kalshi BTC daily ladder observations', 'source': 'kalshi', 'frequency': 'event',
                             'path': 'engine/btc-kalshi-digital/output/btc_pm_results_long/btc_observations.csv'},
    'lab-btc-tail-daily': {'name': 'Kalshi BTC tail strategy, daily P&L', 'source': 'kalshi', 'frequency': '1d',
                           'path': 'engine/btc-kalshi-digital/output/btc_tail_results_long/tail_daily.csv'},
    'lab-btc-tail-trades': {'name': 'Kalshi BTC tail strategy, trades', 'source': 'kalshi', 'frequency': 'event',
                            'path': 'engine/btc-kalshi-digital/output/btc_tail_results_long/tail_trades.csv'},
    'lab-multi-tail-daily': {'name': 'Kalshi multi-market tail, daily P&L (gate 150, P)', 'source': 'kalshi',
                             'frequency': '1d', 'path': 'engine/kalshi-multi-tail/output/gate150/daily_P.csv'},
    'lab-multi-tail-markets': {'name': 'Kalshi multi-market tail, daily P&L by market', 'source': 'kalshi',
                               'frequency': '1d', 'path': 'engine/kalshi-multi-tail/output/gate150/market_daily_P.csv'},
}


def lab_rows():
    rows = []
    for ident, meta in LAB.items():
        p = ROOT / meta['path']
        if not p.exists():
            continue
        df = pd.read_csv(p)
        tcol = next((c for c in TIME_COLS if c in df.columns), None)
        t = pd.to_datetime(df[tcol], utc=True, format='mixed') if tcol else None
        rows.append({'id': ident, 'name': meta['name'], 'origin': 'lab', 'source': meta['source'],
                     'symbols': [ident], 'fields': [c for c in df.columns if c != tcol][:40],
                     'frequency': meta['frequency'], 'rows': len(df), 'status': 'ready',
                     'first_at': t.min().isoformat() if t is not None else None,
                     'last_at': t.max().isoformat() if t is not None else None,
                     'bytes': p.stat().st_size, 'pulled_at': None, 'request': {'source': 'upload', 'symbols': [ident]}})
    return rows


def lab_detail(ident):
    meta = LAB.get(ident)
    if not meta:
        return None
    row = next(r for r in lab_rows() if r['id'] == ident)
    df = pd.read_csv(ROOT / meta['path'])
    to_rows = lambda d: json.loads(d.to_json(orient='split', date_format='iso'))['data']
    series = {}
    if 'pnl' in df.columns and 'day' in df.columns:
        s = df.groupby('day')['pnl'].sum().cumsum()
        step = max(1, math.ceil(len(s) / 240))
        series['cumulative pnl'] = [[pd.Timestamp(i, tz='UTC').isoformat(), float(v)] for i, v in s.iloc[::step].items()]
    return {**row, 'sample': {'columns': list(df.columns), 'head': to_rows(df.head(8)), 'tail': to_rows(df.tail(8)),
                              'series': series}}
