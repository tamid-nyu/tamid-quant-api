"""Slice 2: the runner's honesty rules (unit) and the catalog/run routes (throwaway schema, TEST_DATABASE_URL).

The route tests replace the network loaders with a fixed frame and the Vercel Sandbox with the same
runner started as a local subprocess, so every path except the microVM itself is exercised.
SANDBOX_TEST=1 also runs one real sandbox round trip with network and file access attempts.
"""
import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio import datasets, interface  # noqa: E402

RUNNER = ROOT / 'runner' / 'run.py'


def frame(n=600, seed=1, symbol='SPY'):
    idx = pd.date_range('2020-01-01', periods=n, freq='B', tz='UTC')
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    df = pd.DataFrame({(symbol, 'close'): close}, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=['symbol', 'field'])
    df.index.name = 'ts'
    return df


def run_local(script, df, **settings):
    d = tempfile.mkdtemp()
    os.makedirs(f'{d}/data')
    Path(f'{d}/data/prices.csv.gz').write_bytes(datasets.encode(df))
    Path(f'{d}/script.py').write_text(script)
    job = {'params': settings.pop('params', {'lookback': 50}), 'fee_bps': 1, 'slippage_bps': 5, 'capital': 100000,
           'max_leverage': 2, **settings,
           'datasets': [{'name': 'prices', 'file': 'prices.csv.gz', 'source': 'yahoo', 'tradable': True}]}
    Path(f'{d}/job.json').write_text(json.dumps(job))
    subprocess.run([sys.executable, '-I', str(RUNNER), d], check=True, timeout=120)
    return json.loads(Path(f'{d}/result.json').read_text())


SCRIPT = '''import pandas as pd
DATA = [{"name": "prices", "source": "yahoo", "symbols": ["SPY"], "fields": ["close"], "frequency": "1d",
         "start": "2020-01-01", "end": None, "tradable": True}]
PARAMS = {"lookback": 50}
def positions(data, params):
    close = data["prices"].xs("close", axis=1, level="field")
    return BODY
'''


def script(body):
    return SCRIPT.replace('BODY', body)


def test_frame_round_trip():
    df = frame()
    back = datasets.decode(datasets.encode(df))
    assert list(back.columns) == [('SPY', 'close')]
    assert back.index.tz is not None and len(back) == len(df)
    assert np.allclose(back.values, df.values)


def test_requests_share_one_pull():
    a = datasets.normalize({'source': 'yahoo', 'symbols': ['QQQ', 'SPY'], 'fields': ['close'], 'frequency': '1d',
                            'start': '2020-01-01', 'end': None, 'name': 'x', 'tradable': True})
    b = datasets.normalize({'source': 'yahoo', 'symbols': ['SPY', 'QQQ'], 'fields': ['close'], 'frequency': '1d',
                            'start': '2020-01-01', 'end': None, 'name': 'y'})
    assert datasets.sha(a) == datasets.sha(b)
    with pytest.raises(datasets.DataError):
        datasets.normalize({'source': 'nope', 'symbols': ['A'], 'fields': ['close'], 'start': '2020-01-01'})


def test_no_look_ahead():
    """A script that peeks at tomorrow's close is filled a bar later and earns nothing from the peek."""
    df = frame(n=800, seed=3)
    peek = run_local(script('(close.shift(-1) > close).astype(float)'), df, fee_bps=0, slippage_bps=0)
    assert peek['ok'], peek
    assert abs(peek['metrics']['sharpe'] or 0) < 1.0
    # The same peek filled at t (the cheat) would make a huge Sharpe: check it really is a strong signal.
    r = df[('SPY', 'close')].pct_change().shift(-1)
    cheat = ((r > 0).astype(float) * r).dropna()
    assert cheat.mean() / cheat.std() * np.sqrt(252) > 5


def test_long_only_matches_buy_and_hold_less_costs():
    df = frame()
    res = run_local(script('pd.DataFrame(1.0, index=close.index, columns=close.columns)'), df)
    m = res['metrics']
    assert res['ok'] and m['trades'] == 1
    assert m['total_return'] < m['benchmark_return']
    assert m['fees_paid'] == pytest.approx(100000 * 6 / 1e4, rel=1e-6)
    assert m['max_drawdown'] <= 0


def test_costs_lower_returns():
    df = frame()
    flip = script('((close > close.rolling(params["lookback"]).mean()).astype(float))')
    free = run_local(flip, df, fee_bps=0, slippage_bps=0)['metrics']
    paid = run_local(flip, df, fee_bps=10, slippage_bps=10)['metrics']
    assert paid['total_return'] < free['total_return'] and paid['fees_paid'] > 0


def test_output_checks():
    df = frame()
    lev = run_local(script('pd.DataFrame(3.0, index=close.index, columns=close.columns)'), df)
    assert not lev['ok'] and lev['stage'] == 'output' and 'exceeds' in lev['error']
    sym = run_local(script('pd.DataFrame(1.0, index=close.index, columns=["QQQ"])'), df)
    assert not sym['ok'] and 'not tradable' in sym['error']
    boom = run_local(script('1 / 0'), df)
    assert not boom['ok'] and boom['stage'] == 'script' and 'ZeroDivisionError' in boom['error']


def test_runtime_guard_blocks_files_and_network():
    df = frame()
    f = run_local(script('pd.read_csv("/etc/hosts")'), df)
    assert not f['ok'] and 'File access is not allowed' in f['error']
    n = run_local(script('pd.read_csv("https://example.com/x.csv")'), df)
    assert not n['ok'] and 'not allowed' in n['error']


# ---------------------------------------------------------------- routes
BASE = os.getenv('TEST_DATABASE_URL')


@pytest.fixture()
def client(monkeypatch):
    if not BASE:
        pytest.skip('TEST_DATABASE_URL not set')
    import psycopg
    from psycopg.conninfo import make_conninfo
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from studio import auth, backtests, mailer, routes, sandbox
    schema = 'test_' + secrets.token_hex(4)
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'create schema {schema}')
    monkeypatch.setenv('DATABASE_URL', make_conninfo(BASE, options=f'-c search_path={schema},public'))
    from studio import db
    db.migrate()
    roster = {'member@nyu.edu': {'first_name': 'Mia', 'last_name': 'M', 'semester': 'S26'},
              'other@nyu.edu': {'first_name': 'Oz', 'last_name': 'O', 'semester': 'S26'}}
    monkeypatch.setattr(auth, 'roster_lookup', lambda e: roster.get(e))
    sent = {}
    monkeypatch.setattr(mailer, 'send_code', lambda to, code, first='': sent.__setitem__(to, code))
    monkeypatch.setattr(routes, 'keep_file', lambda member, source, body: source)
    from studio import agent

    def offline(*a, **k):
        raise agent.AgentUnavailable('offline')
    monkeypatch.setattr(agent, 'write', offline)
    blobs = {}
    from shared import storage
    monkeypatch.setattr(storage, 'put', lambda path, body, content_type=None: blobs.__setitem__(path, body))
    monkeypatch.setattr(storage, 'read', lambda path: blobs[path])
    loads = []
    monkeypatch.setattr(datasets, 'load', lambda req: loads.append(req) or frame())
    monkeypatch.setattr(backtests, 'dispatch', lambda request, run_id: None)

    def local_sandbox(job, script_text, frames, oidc=None):
        d = tempfile.mkdtemp()
        os.makedirs(f'{d}/data')
        for name, raw in frames.items():
            Path(f'{d}/data/{name}').write_bytes(raw)
        Path(f'{d}/script.py').write_text(script_text)
        Path(f'{d}/job.json').write_text(json.dumps(job))
        subprocess.run([sys.executable, '-I', str(RUNNER), d], check=True, timeout=120)
        return json.loads(Path(f'{d}/result.json').read_text()), {'network': 'deny-all', 'local': True}
    monkeypatch.setattr(sandbox, 'run', local_sandbox)
    app = FastAPI()
    app.include_router(routes.router)
    app.include_router(backtests.router)
    yield TestClient(app), sent, loads
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'drop schema {schema} cascade')


def sign_in(c, sent, email='member@nyu.edu'):
    assert c.post('/platform/auth/code', json={'email': email}).status_code == 200
    r = c.post('/platform/auth/verify', json={'email': email, 'code': sent[email]})
    return {'Authorization': 'Bearer ' + r.json()['token']}


def new_strategy(c, h, text=None):
    r = c.post('/platform/strategies', json={'text': 'A trend idea. ' * 10, 'name': 'Trend'}, headers=h)
    assert r.status_code == 201, r.text
    sid = r.json()['id']
    body = script('(close > close.rolling(params["lookback"]).mean()).astype(float)') if text is None else text
    r = c.patch(f'/platform/strategies/{sid}', json={'script': body}, headers=h)
    assert r.status_code == 200, r.text
    return sid


def test_pull_run_and_read(client):
    c, sent, loads = client
    h = sign_in(c, sent)
    sid = new_strategy(c, h)
    assert c.get(f'/platform/strategies/{sid}/data', headers=h).json()[0]['dataset'] is None
    pulled = c.post(f'/platform/strategies/{sid}/data', json={}, headers=h).json()
    assert pulled[0]['dataset']['status'] == 'ready' and pulled[0]['dataset']['rows'] == 600
    c.post(f'/platform/strategies/{sid}/data', json={}, headers=h)
    assert len(loads) == 1  # shared, cached pull
    listing = c.get('/platform/datasets', headers=h).json()
    assert any(d['origin'] == 'pulled' for d in listing) and any(d['origin'] == 'lab' for d in listing)
    detail = c.get(f"/platform/datasets/{pulled[0]['dataset']['id']}", headers=h).json()
    assert detail['sample']['columns'] == ['ts', 'SPY.close'] and len(detail['sample']['head']) == 8
    lab = c.get('/platform/datasets/lab-btc-tail-daily', headers=h).json()
    assert lab['rows'] > 100 and lab['sample']['series']

    run = c.post(f'/platform/strategies/{sid}/runs', json={'params': {'lookback': 20}}, headers=h)
    assert run.status_code == 202 and run.json()['status'] == 'queued'
    rid = run.json()['id']
    done = c.post(f'/platform/runs/{rid}/execute', headers=h).json()
    assert done['status'] == 'done', done
    full = c.get(f'/platform/runs/{rid}', headers=h).json()
    assert full['params'] == {'lookback': 20} and full['settings']['fee_bps'] == 1.0
    assert full['settings']['slippage_bps'] == 5.0 and full['metrics']['trades'] > 0
    assert full['period']['start'].startswith('2020-01') and full['sources'][0]['source'] == 'yahoo'
    assert len(full['equity']) == 600
    assert c.get(f'/platform/strategies/{sid}/runs', headers=h).json()[0]['id'] == rid
    # Executing twice does nothing; another member sees nothing.
    assert c.post(f'/platform/runs/{rid}/execute', headers=h).json()['status'] == 'done'
    other = sign_in(c, sent, 'other@nyu.edu')
    assert c.get(f'/platform/runs/{rid}', headers=other).status_code == 404
    assert c.post(f'/platform/strategies/{sid}/runs', json={}, headers=other).status_code == 404


def test_failing_checks_and_script_errors(client):
    c, sent, _ = client
    h = sign_in(c, sent)
    bad = new_strategy(c, h, script('open("/etc/hosts")'))
    r = c.post(f'/platform/strategies/{bad}/runs', json={}, headers=h)
    assert r.status_code == 422 and 'sandbox' in r.json()['detail']
    sneaky = new_strategy(c, h, script('pd.read_csv("/etc/hosts")'))
    rid = c.post(f'/platform/strategies/{sneaky}/runs', json={}, headers=h).json()['id']
    out = c.post(f'/platform/runs/{rid}/execute', headers=h).json()
    assert out['status'] == 'failed' and out['stage'] == 'script' and 'File access' in out['error']


def test_daily_run_limit(client, monkeypatch):
    from studio import backtests
    c, sent, _ = client
    monkeypatch.setattr(backtests, 'RUN_DAILY_LIMIT', 1)
    h = sign_in(c, sent)
    sid = new_strategy(c, h)
    assert c.post(f'/platform/strategies/{sid}/runs', json={}, headers=h).status_code == 202
    assert c.post(f'/platform/strategies/{sid}/runs', json={}, headers=h).status_code == 429


@pytest.mark.skipif(not os.getenv('SANDBOX_TEST'), reason='SANDBOX_TEST not set')
def test_real_sandbox_isolation(monkeypatch):
    if not BASE:
        pytest.skip('TEST_DATABASE_URL not set')
    import psycopg
    from psycopg.conninfo import make_conninfo
    from studio import db, sandbox
    schema = 'test_' + secrets.token_hex(4)
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'create schema {schema}')
    monkeypatch.setenv('DATABASE_URL', make_conninfo(BASE, options=f'-c search_path={schema},public'))
    try:
        db.migrate()
        real_sandbox_checks(sandbox)
    finally:
        with psycopg.connect(BASE, autocommit=True) as c:
            c.execute(f'drop schema {schema} cascade')


def real_sandbox_checks(sandbox):
    raw = datasets.encode(frame())
    job = {'params': {'lookback': 50}, 'fee_bps': 1, 'slippage_bps': 5, 'capital': 100000, 'max_leverage': 2,
           'datasets': [{'name': 'prices', 'file': 'prices.csv.gz', 'source': 'yahoo', 'tradable': True}]}
    ok, info = sandbox.run(job, script('(close > close.rolling(50).mean()).astype(float)'), {'prices.csv.gz': raw})
    assert ok['ok'] and info['network'] == 'deny-all'
    env, _ = sandbox.run(job, script('(print(dict(__import__("os").environ)), (close > 0).astype(float))[1]'),
                         {'prices.csv.gz': raw})
    assert env['ok'] and 'PATH' in env['log']
    for secret in ('DATABASE_URL', 'BLOB_READ_WRITE_TOKEN', 'GOOGLE_REFRESH_TOKEN', 'VERCEL_OIDC_TOKEN'):
        assert secret not in env['log']
    net, _ = sandbox.run(job, script('pd.read_csv("https://example.com/x.csv")'), {'prices.csv.gz': raw})
    assert not net['ok']


def test_unresolved_symbols_show_on_their_data_row(client):
    c, sent, _ = client
    h = sign_in(c, sent)
    sid = new_strategy(c, h)
    from studio import db
    from studio.db import Jsonb
    miss = {'name': 'prices', 'source': 'yahoo', 'symbol': 'SPY', 'detail': 'Yahoo: SPY: no data',
            'candidates': [{'symbol': 'VOO', 'title': 'Vanguard S&P 500 ETF'}]}
    gone = {**miss, 'symbol': 'QQQ'}  # a symbol no longer in DATA is not shown
    db.run('update strategies set review = %s where id::text = %s',
           (Jsonb({'missing': [], 'assumptions': [], 'questions': [], 'unresolved': [miss, gone]}), sid))
    rows = c.get(f'/platform/strategies/{sid}/data', headers=h).json()
    assert rows[0]['unresolved'] == [miss]
    # Once the entry pulls, the row is no longer missing.
    pulled = c.post(f'/platform/strategies/{sid}/data', json={}, headers=h).json()
    assert pulled[0]['dataset']['status'] == 'ready' and pulled[0]['unresolved'] == []
