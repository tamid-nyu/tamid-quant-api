"""Real market symbols for the strategy agent.

search() looks symbols up by keywords on each source, so the agent writes DATA from real tickers and
never invents one. validate() checks every symbol of a DATA list with a cheap pull (one symbol at a
time, coarse bars) through the same loaders the backtester uses, so a symbol that passes here pulls
there. Both only read public market APIs.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import requests
from studio import datasets

SEARCHABLE = ('kalshi', 'polymarket', 'yahoo', 'coinbase', 'fred')
KALSHI_SEARCH = 'https://api.elections.kalshi.com/v1/search/series'
KALSHI_API = 'https://api.elections.kalshi.com/trade-api/v2'
POLY_SEARCH = 'https://gamma-api.polymarket.com/public-search'
YAHOO_SEARCH = 'https://query1.finance.yahoo.com/v1/finance/search'
COINBASE_PRODUCTS = 'https://api.exchange.coinbase.com/products'
FRED_SEARCH = 'https://fred.stlouisfed.org/searchresults/'
# Coarse bars are enough to prove a symbol exists and has history; one request per symbol.
COARSE = {'yahoo': '1mo', 'kalshi': '1d', 'coinbase': '1d', 'polymarket': '1d'}
FREQS = {'yahoo': datasets.YAHOO_INTERVAL, 'kalshi': datasets.KALSHI_PERIOD, 'coinbase': datasets.COINBASE_GRAN,
         'polymarket': datasets.POLY_FIDELITY}
FIELDS = {'yahoo': {'open', 'high', 'low', 'close', 'volume', 'adj_close'},
          'coinbase': {'open', 'high', 'low', 'close', 'volume'},
          'kalshi': {'yes_bid', 'yes_ask', 'price', 'volume', 'open_interest', 'close'},
          'polymarket': {'price', 'close'}, 'fred': {'value', 'close'}}
YAHOO_INTRADAY_DAYS = {'1m': 29, '5m': 59, '1h': 729}
POLY_INTRADAY_DAYS = 840
STOP = {'the', 'a', 'an', 'of', 'for', 'and', 'or', 'to', 'in', 'on', 'by', 'will', 'kalshi', 'polymarket', 'market',
        'markets', 'probability', 'probabilities', 'daily', 'price', 'prices', 'data', 'yes', 'contract', 'contracts',
        'close', 'closing', 'index', 'risk', 'factor', 'poly', 'us', 'u.s.', 'is', 'be', 'with', 'from', 'this', 'that'}
_products = {'at': 0.0, 'items': []}
COIN_NAMES = {'bitcoin': 'btc', 'ethereum': 'eth', 'ether': 'eth', 'solana': 'sol', 'dogecoin': 'doge', 'ripple': 'xrp',
              'cardano': 'ada', 'litecoin': 'ltc', 'avalanche': 'avax', 'chainlink': 'link', 'polkadot': 'dot',
              'dollar': 'usd', 'usdollar': 'usd', 'euro': 'eur'}


def _json(url, params=None, timeout=15, headers=None):
    r = requests.get(url, params=params, headers=datasets.UA if headers is None else headers, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _day(v):
    if v in (None, '', 0):
        return None
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v, timezone.utc).date().isoformat()
    return str(v)[:10]


# ---------------------------------------------------------------- search
def search_kalshi(query, limit):
    page = _json(KALSHI_SEARCH, {'query': query, 'page_size': 10}).get('current_page') or []
    by_series = {}
    for ev in page:
        st = ev.get('series_ticker') or ''
        for m in ev.get('markets') or []:
            sub = m.get('yes_subtitle') or ''
            by_series.setdefault(st, []).append({
                'symbol': m.get('ticker'), 'title': f"{ev.get('event_title') or ''}{' · ' + sub if sub else ''}",
                'series': st, 'opened': _day(m.get('open_ts')), 'closes': _day(m.get('close_ts')),
                'status': f"settled {m['result']}" if m.get('result') else 'open', 'event_volume': ev.get('total_volume')})
    # Settled markets carry the history a backtest needs; Kalshi keeps them under /historical.
    for st in [s for s in by_series if s][:3]:
        try:
            old = _json(f'{KALSHI_API}/historical/markets', {'series_ticker': st, 'limit': 12}).get('markets') or []
        except Exception:  # noqa: BLE001 - the open markets are still useful
            old = []
        by_series[st] += [{'symbol': m.get('ticker'), 'title': m.get('title') or m.get('yes_sub_title') or '',
                           'series': st, 'opened': _day(m.get('open_time')), 'closes': _day(m.get('close_time')),
                           'status': f"settled {m.get('result') or ''}".strip()} for m in old]
    # Each series' open markets then its settled ones, a few per series first so several series show.
    seen, rows, rest = set(), [], []
    for group in by_series.values():
        fresh = [r for r in group if r['symbol'] and r['symbol'] not in seen]
        seen.update(r['symbol'] for r in fresh)
        rows += fresh[:4]
        rest += fresh[4:]
    return (rows + rest)[:limit]


def search_polymarket(query, limit):
    d = _json(POLY_SEARCH, {'q': query, 'limit_per_type': 10, 'events_status': 'all', 'keep_closed_markets': 1})
    rows = []
    for ev in d.get('events') or []:
        for m in ev.get('markets') or []:
            if not m.get('slug'):
                continue
            rows.append({'symbol': m['slug'], 'title': m.get('question') or ev.get('title') or '',
                         'opened': _day(m.get('startDate') or ev.get('startDate')),
                         'closes': _day(m.get('endDate') or ev.get('endDate')),
                         'status': 'closed' if m.get('closed') else 'open',
                         'volume': round(float(m.get('volume') or 0))})
    return rows[:limit]


def search_yahoo(query, limit):
    d = _json(YAHOO_SEARCH, {'q': query, 'quotesCount': min(limit, 15), 'newsCount': 0})
    return [{'symbol': q['symbol'], 'title': q.get('longname') or q.get('shortname') or '',
             'type': q.get('quoteType'), 'exchange': q.get('exchDisp') or q.get('exchange')}
            for q in d.get('quotes') or [] if q.get('symbol')][:limit]


def search_coinbase(query, limit):
    if time.time() - _products['at'] > 3600 or not _products['items']:
        _products['items'] = _json(COINBASE_PRODUCTS)
        _products['at'] = time.time()
    words = [COIN_NAMES.get(w, w) for w in re.split(r'[\s/-]+', query.lower()) if w]
    rows = []
    for p in _products['items']:
        hay = f"{p.get('id')} {p.get('display_name')} {p.get('base_currency')} {p.get('quote_currency')}".lower()
        if p.get('status') == 'online' and all(w in hay for w in words):
            rows.append({'symbol': p['id'], 'title': p.get('display_name') or p['id']})
    rows.sort(key=lambda r: (not r['symbol'].endswith('-USD'), r['symbol']))
    return rows[:limit]


def search_fred(query, limit):
    # FRED's edge refuses browser-like user agents from cloud addresses; the library default passes.
    r = requests.get(FRED_SEARCH, params={'st': query}, timeout=15)
    r.raise_for_status()
    rows, seen = [], set()
    for ident, text in re.findall(r'href="/series/([A-Z0-9_]+)"[^>]*>(.*?)</a>', r.text, re.S):
        title = re.sub(r'<[^>]+>|\s+', ' ', text).strip()
        if ident not in seen and title:
            seen.add(ident)
            rows.append({'symbol': ident, 'title': title})
    return rows[:limit]


SEARCH = {'kalshi': search_kalshi, 'polymarket': search_polymarket, 'yahoo': search_yahoo,
          'coinbase': search_coinbase, 'fred': search_fred}


def search(source, query, limit=10):
    source = str(source or '').lower()
    if source not in SEARCH:
        return {'error': f'Search covers {", ".join(SEARCHABLE)}'}
    query = str(query or '').strip()[:120]
    if not query:
        return {'error': 'Give a query'}
    limit = max(1, min(int(limit or 10), 25))
    try:
        rows = SEARCH[source](query, limit)
    except Exception as e:  # noqa: BLE001 - a lookup failure goes back to the agent as data
        return {'source': source, 'query': query, 'error': f'{type(e).__name__}: {str(e)[:200]}', 'results': []}
    return {'source': source, 'query': query, 'results': rows}


# ---------------------------------------------------------------- existence and history checks
def _days(start, end):
    a = date.fromisoformat(start)
    b = date.fromisoformat(end) if end else date.today()
    return (b - a).days


def entry_problem(item):
    """A problem with a DATA entry as a whole (frequency, fields, window), or None."""
    source, freq = item.get('source'), item.get('frequency') or '1d'
    if source in datasets.UNAVAILABLE:
        return datasets.UNAVAILABLE[source]
    if source in FREQS and freq not in FREQS[source]:
        return f"{source} has {', '.join(FREQS[source])} bars, not {freq}"
    fields = {str(f).lower() for f in item.get('fields') or []}
    if source in FIELDS and fields - FIELDS[source]:
        return (f"{source} has no field {', '.join(sorted(fields - FIELDS[source]))}; "
                f"available: {', '.join(sorted(FIELDS[source]))}")
    start, end = item.get('start'), item.get('end')
    if not start:
        return 'start is required'
    if source == 'yahoo' and freq in YAHOO_INTRADAY_DAYS and _days(start, end) > YAHOO_INTRADAY_DAYS[freq]:
        return f'Yahoo keeps {freq} bars for about {YAHOO_INTRADAY_DAYS[freq]} days; start later or use 1d'
    if source == 'polymarket' and freq != '1d' and _days(start, end) > POLY_INTRADAY_DAYS:
        return 'Intraday Polymarket history is limited to about two years; start later or use 1d'
    if source == 'coinbase' and _days(start, end) * 86400 / datasets.COINBASE_GRAN[freq] > datasets.MAX_ROWS:
        return 'Too many Coinbase candles; start later or use a coarser frequency'
    return None


def probe(source, symbol, frequency, start, end=None):
    """Pull one symbol cheaply. Returns {'symbol', 'ok', 'detail', 'first', 'last'}."""
    freq = frequency if source == 'yahoo' and frequency in YAHOO_INTRADAY_DAYS else COARSE.get(source, frequency)
    req = {'source': source, 'symbols': [symbol], 'fields': ['value' if source == 'fred' else 'close'],
           'frequency': freq, 'start': start, 'end': end}
    try:
        df = datasets.LOADERS[source](req)
    except datasets.DataError as e:
        return {'symbol': symbol, 'ok': False, 'detail': str(e)}
    except Exception as e:  # noqa: BLE001 - an upstream error counts as "does not pull"
        detail = getattr(e, 'detail', None) or str(e)
        return {'symbol': symbol, 'ok': False, 'detail': f'{type(e).__name__}: {str(detail)[:200]}'}
    rows = df.dropna(how='all') if df is not None else None
    if rows is None or rows.empty:
        return {'symbol': symbol, 'ok': False, 'detail': f'{source} has no rows for {symbol} in this window'}
    return {'symbol': symbol, 'ok': True, 'detail': '', 'first': rows.index[0].date().isoformat(),
            'last': rows.index[-1].date().isoformat()}


def check(source, symbols, frequency='1d', start=None, end=None, cache=None):
    """The agent's check_symbols tool: does each symbol pull for this source, frequency and window?"""
    source = str(source or '').lower()
    symbols = [str(s).strip() for s in (symbols or []) if str(s).strip()][:datasets.MAX_SYMBOLS]
    item = {'source': source, 'symbols': symbols, 'fields': [], 'frequency': frequency or '1d',
            'start': start or '2020-01-01', 'end': end}
    if source not in datasets.LOADERS and source not in datasets.UNAVAILABLE:
        return {'error': f'Unknown source {source}'}
    problem = entry_problem(item)
    if problem:
        return {'source': source, 'ok': False, 'detail': problem}
    return {'source': source, 'results': _probe_many([(item, s) for s in symbols], cache)}


def _probe_many(pairs, cache):
    cache = {} if cache is None else cache
    todo = {}
    for item, s in pairs:
        key = (item['source'], s, item.get('frequency') or '1d', item.get('start'), item.get('end'))
        if key not in cache and key not in todo:
            todo[key] = (item['source'], s, item.get('frequency') or '1d', item.get('start'), item.get('end'))
    if todo:
        with ThreadPoolExecutor(max_workers=min(8, len(todo))) as pool:
            for key, res in zip(todo, pool.map(lambda a: probe(*a), todo.values())):
                cache[key] = res
    return [cache[(item['source'], s, item.get('frequency') or '1d', item.get('start'), item.get('end'))]
            for item, s in pairs]


def validate(spec, cache=None):
    """Every symbol in a DATA list that will not pull: [{name, source, symbol, detail}].

    symbol is None when the whole entry is wrong (frequency, fields, window). Uploads and calendars
    are lab data with their own ids and are not checked here."""
    problems, pairs = [], []
    for item in spec or []:
        if not isinstance(item, dict):
            continue
        source = str(item.get('source') or '').lower()
        if source in ('upload', 'calendar'):
            continue
        item = {**item, 'source': source}
        problem = entry_problem(item)
        if problem:
            problems.append({'name': item.get('name'), 'source': source, 'symbol': None, 'detail': problem})
            continue
        pairs += [(item, str(s)) for s in item.get('symbols') or []]
    for (item, s), res in zip(pairs, _probe_many(pairs, cache)):
        if not res['ok']:
            problems.append({'name': item.get('name'), 'source': item['source'], 'symbol': s, 'detail': res['detail'],
                             'description': item.get('description') or ''})
    return problems


def queries(problem):
    """Search phrases for a symbol that does not exist: its readable words, then the entry's description."""
    out = []
    sym = problem.get('symbol') or ''
    words = [w for w in re.split(r'[-_.\s]+', re.sub(r'^(KX|POLY-?)', '', sym, flags=re.I))
             if w and not re.search(r'\d', w) and w.lower() not in STOP]
    if words:
        out.append(' '.join(words).lower())
    desc = [w for w in re.findall(r"[A-Za-z][A-Za-z'.]+", problem.get('description') or problem.get('name') or '')
            if w.lower() not in STOP][:4]
    if desc:
        out.append(' '.join(desc).lower())
    return list(dict.fromkeys(out))


def candidates(problem, limit=5):
    """Real symbols close to one that does not pull, from the same source."""
    if problem.get('source') not in SEARCH or not problem.get('symbol'):
        return []
    for q in queries(problem):
        res = search(problem['source'], q, limit)
        if res.get('results'):
            return res['results'][:limit]
    return []
