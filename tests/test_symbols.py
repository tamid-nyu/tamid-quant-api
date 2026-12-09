"""Symbol search and DATA symbol checks, with every market API faked."""
import sys
from pathlib import Path
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import datasets, symbols  # noqa: E402

REAL = {'kalshi': {'KXGOVTSHUTDOWN-26OCT01'}, 'yahoo': {'LMT', 'RTX'}, 'polymarket': {'will-china-invade-taiwan-in-2025'},
        'fred': {'DGS10'}, 'coinbase': {'BTC-USD'}}


@pytest.fixture()
def loaders(monkeypatch):
    seen = []

    def make(source):
        def load(req):
            seen.append((source, req['symbols'][0], req['frequency']))
            s = req['symbols'][0]
            if s not in REAL[source]:
                raise datasets.DataError(f'{source} has no market {s}')
            idx = pd.date_range('2025-01-01', periods=5, freq='D', tz='UTC')
            return pd.DataFrame({(s, req['fields'][0]): range(5)}, index=idx)
        return load
    monkeypatch.setattr(datasets, 'LOADERS', {**datasets.LOADERS, **{k: make(k) for k in REAL}})
    return seen


def entry(name, source, syms, **kw):
    return {'name': name, 'source': source, 'symbols': syms, 'fields': ['close'], 'frequency': '1d',
            'start': '2025-01-01', 'end': None, **kw}


def test_validate_flags_only_symbols_that_do_not_pull(loaders):
    spec = [entry('jedi', 'yahoo', ['LMT', 'RTX']),
            entry('politics', 'kalshi', ['KXCR-NDAA', 'KXGOVTSHUTDOWN-26OCT01'], description='NDAA odds'),
            entry('geo', 'polymarket', ['POLY-GEOPOLITICAL-RISK']),
            entry('rates', 'fred', ['DGS10'], fields=['value']),
            entry('lab', 'upload', ['lab-btc-tail-daily'])]
    problems = symbols.validate(spec)
    assert [(p['name'], p['symbol']) for p in problems] == [('politics', 'KXCR-NDAA'), ('geo', 'POLY-GEOPOLITICAL-RISK')]
    assert problems[0]['detail'] == 'kalshi has no market KXCR-NDAA' and problems[0]['description'] == 'NDAA odds'
    # Coarse bars, one symbol per request, and uploads are not probed.
    assert ('yahoo', 'LMT', '1mo') in loaders and ('kalshi', 'KXCR-NDAA', '1d') in loaders
    assert not any(s == 'upload' for s, _, _ in loaders)


def test_probe_results_are_cached(loaders):
    cache = {}
    spec = [entry('a', 'yahoo', ['LMT']), entry('b', 'yahoo', ['LMT', 'RTX'])]
    symbols.validate(spec, cache)
    symbols.validate(spec, cache)
    assert sorted(s for _, s, _ in loaders) == ['LMT', 'RTX']


def test_whole_entry_problems(loaders):
    bad = [entry('k', 'kalshi', ['KXGOVTSHUTDOWN-26OCT01'], frequency='5m'),
           entry('p', 'polymarket', ['will-china-invade-taiwan-in-2025'], fields=['probability']),
           entry('y', 'yahoo', ['LMT'], frequency='1m', start='2020-01-01'),
           entry('o', 'options', ['SPY'])]
    problems = symbols.validate(bad)
    assert [p['symbol'] for p in problems] == [None] * 4
    assert '5m' in problems[0]['detail'] and 'probability' in problems[1]['detail']
    assert 'Yahoo keeps 1m bars' in problems[2]['detail'] and 'licensed' in problems[3]['detail']
    assert loaders == []


def test_check_tool_reports_dates(loaders):
    res = symbols.check('yahoo', ['LMT', 'NOPE'], '1d', '2025-01-01')
    assert res['results'][0] == {'symbol': 'LMT', 'ok': True, 'detail': '', 'first': '2025-01-01', 'last': '2025-01-05'}
    assert res['results'][1]['ok'] is False
    assert symbols.check('kalshi', ['X-1'], 'event', '2025-01-01')['ok'] is False


def test_search_kalshi_lists_open_then_settled_markets(monkeypatch):
    def fake(url, params=None, timeout=15, headers=None):
        if url == symbols.KALSHI_SEARCH:
            return {'current_page': [{'series_ticker': 'KXNDAA', 'event_title': 'When will the FY2027 NDAA become law?',
                                      'total_volume': 17790, 'markets': [
                                          {'ticker': 'KXNDAA-26JUL-26DEC25', 'yes_subtitle': 'Before Dec 25',
                                           'open_ts': '2026-07-09T00:00:00Z', 'close_ts': '2026-12-25T00:00:00Z',
                                           'result': ''}]}]}
        assert url.endswith('/historical/markets') and params['series_ticker'] == 'KXNDAA'
        return {'markets': [{'ticker': 'KXNDAA-25DEC', 'title': 'FY2026 NDAA', 'open_time': '2025-06-01T00:00:00Z',
                             'close_time': '2025-12-20T00:00:00Z', 'result': 'yes'}]}
    monkeypatch.setattr(symbols, '_json', fake)
    rows = symbols.search('kalshi', 'ndaa')['results']
    assert [(r['symbol'], r['status'], r['opened']) for r in rows] == [
        ('KXNDAA-26JUL-26DEC25', 'open', '2026-07-09'), ('KXNDAA-25DEC', 'settled yes', '2025-06-01')]


def test_search_errors_come_back_as_data(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError('down')
    monkeypatch.setattr(symbols, '_json', boom)
    res = symbols.search('polymarket', 'taiwan')
    assert res['results'] == [] and 'down' in res['error']
    assert 'error' in symbols.search('bloomberg', 'x') and 'error' in symbols.search('yahoo', ' ')


def test_candidate_queries_use_readable_words():
    assert symbols.queries({'symbol': 'KXTAIWAN-CONFLICT', 'description': ''}) == ['taiwan conflict']
    assert symbols.queries({'symbol': 'POLY-US-FISCAL-RISK', 'description': 'Polymarket fiscal stress odds'}) == [
        'fiscal', 'fiscal stress odds']


def test_polymarket_loader_finds_closed_markets(monkeypatch):
    asked = []

    class R:
        def __init__(self, body):
            self.ok, self.status_code, self._b = True, 200, body

        def json(self):
            return self._b

    def get(url, params=None, headers=None, timeout=None):
        asked.append(dict(params or {}))
        if 'gamma' in url:
            return R([{'clobTokenIds': '["123"]'}] if params.get('closed') == 'true' else [])
        return R({'history': [{'t': 1738195205, 'p': 0.12}, {'t': 1738281605, 'p': 0.1}]})
    monkeypatch.setattr(datasets.requests, 'get', get)
    df = datasets.polymarket({'symbols': ['will-china-invade-taiwan-in-2025'], 'fields': ['close'], 'frequency': '1d',
                              'start': '2025-01-01', 'end': '2025-12-31'})
    assert len(df) == 2 and asked[0].get('closed') is None and asked[1]['closed'] == 'true'
