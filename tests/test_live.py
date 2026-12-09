"""Slice 4: live paper trading. Marks (unit), the runner's live mode (local subprocess), and the routes in a throwaway
schema (TEST_DATABASE_URL) with the loaders faked and the sandbox replaced by the same runner run locally."""
import json
import os
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio import datasets, live  # noqa: E402

RUNNER = ROOT / 'runner' / 'run.py'
BASE = os.getenv('TEST_DATABASE_URL')
SETTINGS = {'fee_bps': 1.0, 'slippage_bps': 5.0, 'max_leverage': 2.0, 'rebalance_band': 0.05}


def frame(n=300, seed=3):
    idx = pd.date_range('2025-01-01', periods=n, freq='B', tz='UTC')
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0004, 0.01, n)))
    df = pd.DataFrame({('SPY', 'close'): close}, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=['symbol', 'field'])
    df.index.name = 'ts'
    return df


SCRIPT = '''import pandas as pd
DATA = [{"name": "prices", "source": "yahoo", "symbols": ["SPY"], "fields": ["close"], "frequency": "1d",
         "start": "2025-01-01", "end": "2025-06-30", "tradable": True}]
PARAMS = {"lookback": 20}
def positions(data, params):
    close = data["prices"].xs("close", axis=1, level="field")
    return BODY
'''


def script(body='(close > close.rolling(params["lookback"]).mean()).astype(float)'):
    return SCRIPT.replace('BODY', body)


def run_local(job, script_text, frames, oidc=None):
    d = tempfile.mkdtemp()
    os.makedirs(f'{d}/data')
    for name, raw in frames.items():
        Path(f'{d}/data/{name}').write_bytes(raw)
    Path(f'{d}/script.py').write_text(script_text)
    Path(f'{d}/job.json').write_text(json.dumps(job))
    subprocess.run([sys.executable, '-I', str(RUNNER), d], check=True, timeout=120)
    return json.loads(Path(f'{d}/result.json').read_text()), {'network': 'deny-all', 'local': True, 'total_ms': 1}


# ---------------------------------------------------------------- marks
def decision(at, price, weight):
    return {'data_at': at, 'weights': {'SPY': weight} if weight else {}, 'prices': {'SPY': price},
            'price_at': {'SPY': at}, 'symbols': ['SPY'], 'kalshi': []}


def test_marks_use_only_later_prices():
    t1 = live.mark(None, None, decision('2025-01-01', 100.0, 1.0), SETTINGS, 100_000)
    assert t1['equity'] == 100_000 and t1['held'] == {} and t1['filled'] == {} and t1['positions'] == {'SPY': 1.0}
    assert t1['benchmark'] == 100_000
    # Tick 2: the price moved 100 -> 110 BEFORE the fill, so the decision at tick 1 earns nothing from it.
    t2 = live.mark(t1, t1, decision('2025-01-02', 110.0, 1.0), SETTINGS, 100_000)
    fee = 100_000 * 6 / 1e4
    assert t2['filled'] == {'SPY': 1.0} and abs(t2['fees'] - fee) < 1e-6
    assert abs(t2['equity'] - (100_000 - fee)) < 1e-6 and t2['held'] == {'SPY': 1.0}
    assert abs(t2['benchmark'] - 110_000) < 1e-6
    # Tick 3: held since tick 2's price, it earns 110 -> 121 (+10%), no new trade.
    t3 = live.mark(t2, t1, decision('2025-01-03', 121.0, 0.0), SETTINGS, 100_000)
    assert t3['filled'] == {} and abs(t3['equity'] - (100_000 - fee) * 1.1) < 1e-6
    # Tick 4: the flat decision from tick 3 fills at tick 4's price; the move to that price is still earned.
    t4 = live.mark(t3, t1, decision('2025-01-06', 133.1, 0.0), SETTINGS, 100_000)
    assert t4['filled'] == {'SPY': -1.0} and t4['held'] == {}
    assert abs(t4['equity'] - ((100_000 - fee) * 1.21 * (1 - 6 / 1e4))) < 1e-4


def test_short_and_kalshi_fee():
    d = {'data_at': 'a', 'weights': {'K': -0.5}, 'prices': {'K': 0.3}, 'price_at': {}, 'symbols': ['K'], 'kalshi': ['K']}
    t1 = live.mark(None, None, d, SETTINGS, 10_000)
    t2 = live.mark(t1, t1, {**d, 'data_at': 'b', 'prices': {'K': 0.4}}, SETTINGS, 10_000)
    # Buying NO at 1 - 0.4 = 0.6: fee 0.07 x (1 - 0.6) per dollar, plus slippage.
    assert abs(t2['fees'] - 0.5 * 10_000 * (0.07 * 0.4 + 5 / 1e4)) < 1e-6 and t2['held'] == {'K': -0.5}
    t3 = live.mark(t2, t1, {**d, 'data_at': 'c', 'prices': {'K': 0.2}}, SETTINGS, 10_000)
    marked = t2['equity'] * (1 + -0.5 * (0.2 / 0.4 - 1))  # short YES gains as the price halves
    drift = -0.5 - (-0.5 * 0.5 / 1.25)  # the short shrank to -0.2 of equity; back to -0.5 sells YES at 0.2
    assert abs(t3['equity'] - marked * (1 - abs(drift) * (0.07 * (1 - 0.8) + 5 / 1e4))) < 1e-6


def test_runner_live_mode_reports_the_last_bar():
    df = frame()
    job = {**SETTINGS, 'mode': 'live', 'params': {'lookback': 20},
           'datasets': [{'name': 'prices', 'file': 'prices.csv.gz', 'source': 'yahoo', 'tradable': True}]}
    out, _ = run_local(job, script(), {'prices.csv.gz': datasets.encode(df)})
    assert out['ok'], out
    lv = out['live']
    assert lv['data_at'] == df.index[-1].isoformat()
    assert abs(lv['prices']['SPY'] - df[('SPY', 'close')].iloc[-1]) < 1e-6
    close = df[('SPY', 'close')]
    expect = float(close.iloc[-1] > close.rolling(20).mean().iloc[-1])
    assert lv['weights'].get('SPY', 0.0) == expect
    # A script that peeks at the future cannot: the newest bar has no future. Output checks still apply.
    bad, _ = run_local(job, script('close * 0 + 5'), {'prices.csv.gz': datasets.encode(df)})
    assert not bad['ok'] and bad['stage'] == 'output'


def test_ticks_refresh_data_within_the_cadence():
    assert live.FRESH <= timedelta(minutes=5)


def test_stale_storage_reads_are_retried(monkeypatch):
    old, new = frame(100), frame(101)
    reads = [datasets.encode(old), datasets.encode(new)]
    monkeypatch.setattr(datasets, 'read_frame', lambda row: reads.pop(0))
    row = {'name': 'x', 'last_at': new.index[-1].to_pydatetime()}
    assert datasets.decode(live.current_frame(row, waits=(0, 0))).index[-1] == new.index[-1]
    reads[:] = [datasets.encode(old)] * 2
    with pytest.raises(datasets.DataError):
        live.current_frame(row, waits=(0, 0))


def test_due_boundaries():
    at = datetime(2026, 12, 9, 21, 30, tzinfo=timezone.utc)
    assert live.boundary('day', at) == datetime(2026, 12, 8, 22, tzinfo=timezone.utc)
    assert live.boundary('day', at + timedelta(hours=1)) == datetime(2026, 12, 9, 22, tzinfo=timezone.utc)
    assert live.boundary('hour', at) == datetime(2026, 12, 9, 21, tzinfo=timezone.utc)
    dep = {'status': 'active', 'cadence': 'day', 'checked_at': datetime(2026, 12, 9, 7, tzinfo=timezone.utc)}
    assert not live.due(dep, at) and live.due(dep, at + timedelta(hours=1))
    assert live.due({**dep, 'checked_at': None}, at) and not live.due({**dep, 'status': 'stopped'}, at)


# ---------------------------------------------------------------- routes
@pytest.fixture()
def client(monkeypatch):
    if not BASE:
        pytest.skip('TEST_DATABASE_URL not set')
    import psycopg
    from psycopg.conninfo import make_conninfo
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from studio import agent, auth, mailer, routes, sandbox, social

    schema = 'test_' + secrets.token_hex(4)
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'create schema {schema}')
    monkeypatch.setenv('DATABASE_URL', make_conninfo(BASE, options=f'-c search_path={schema},public'))
    monkeypatch.setenv('CRON_SECRET', 'cron-test')
    from studio import db
    db.migrate()
    monkeypatch.setattr(auth, 'roster_lookup', lambda e: {'first_name': e[0].upper(), 'last_name': 'X', 'semester': 'S26'})
    sent = {}
    monkeypatch.setattr(mailer, 'send_code', lambda to, code, first='': sent.__setitem__(to, code))
    monkeypatch.setattr(agent, 'write', lambda *a, **k: (_ for _ in ()).throw(agent.AgentUnavailable('off')))
    monkeypatch.setattr(routes, 'keep_file', lambda member, source, body: source)
    monkeypatch.setattr(social, 'board_rows', lambda: [])
    blobs = {}
    from shared import storage
    monkeypatch.setattr(storage, 'put', lambda path, body, content_type=None: blobs.__setitem__(path, body))
    monkeypatch.setattr(storage, 'read', lambda path: blobs[path])
    bars = {'n': 200}
    loads = []
    monkeypatch.setattr(datasets, 'load', lambda req: loads.append(req) or frame(bars['n']))
    monkeypatch.setattr(sandbox, 'run', run_local)
    monkeypatch.setattr(live, 'FRESH', timedelta(0))
    dispatched = []
    monkeypatch.setattr(live, 'dispatch', lambda base, dep_id: dispatched.append(str(dep_id)) or True)
    app = FastAPI()
    for r in (routes.router, social.router, live.router):
        app.include_router(r)
    yield TestClient(app), sent, bars, loads, dispatched
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'drop schema {schema} cascade')


def sign_in(c, sent, email):
    assert c.post('/platform/auth/code', json={'email': email}).status_code == 200
    r = c.post('/platform/auth/verify', json={'email': email, 'code': sent[email]})
    return {'Authorization': 'Bearer ' + r.json()['token']}


def published(c, h, name='Trend', body=None):
    r = c.post('/platform/strategies', json={'text': 'A trend idea. ' * 10, 'name': name}, headers=h)
    sid = r.json()['id']
    assert c.patch(f'/platform/strategies/{sid}', json={'script': body or script()}, headers=h).status_code == 200
    assert c.post(f'/platform/strategies/{sid}/publish', headers=h).json()['status'] == 'published'
    return sid


def test_connect_tick_and_read(client):
    from studio import db
    c, sent, bars, loads, dispatched = client
    a, r = sign_in(c, sent, 'author@nyu.edu'), sign_in(c, sent, 'reader@nyu.edu')
    draft = c.post('/platform/strategies', json={'text': 'idea ' * 30, 'name': 'Draft'}, headers=a).json()['id']
    assert c.post(f'/platform/strategies/{draft}/live', json={}, headers=a).status_code == 409  # not published
    sid = published(c, a)
    assert c.post(f'/platform/strategies/{sid}/live', json={}, headers=r).status_code == 404  # not the owner
    dep = c.post(f'/platform/strategies/{sid}/live', json={'capital': 50000}, headers=a)
    assert dep.status_code == 201, dep.text
    dep = dep.json()
    assert dep['version'] == 2 and dep['cadence'] == 'day' and dep['capital'] == 50000 and dispatched == [dep['id']]
    assert c.post(f'/platform/strategies/{sid}/live', json={}, headers=a).status_code == 409  # already connected

    # Tick 1 decides; a repeat with no new bar records nothing; new bars mark and fill.
    assert c.post(f"/platform/live/{dep['id']}/tick").status_code == 401
    first = c.post(f"/platform/live/{dep['id']}/tick", headers={'Authorization': 'Bearer cron-test'}).json()
    assert first['result'] == 'tick' and first['seq'] == 1, first
    assert loads[-1]['end'] is None  # live data runs through today even though DATA had an end date
    assert live.tick(dep['id'])['result'] == 'no new bar'
    bars['n'] = 201
    assert live.tick(dep['id'])['result'] == 'tick'
    bars['n'] = 203
    third = live.tick(dep['id'])
    assert third['result'] == 'tick' and third['seq'] == 3

    view = c.get(f'/platform/strategies/{sid}/live', headers=r).json()  # any member sees a published record
    cur = view['current']
    assert view['connected'] and not view['is_owner'] and cur['metrics']['ticks'] == 3 and len(cur['equity']) == 3
    assert cur['equity'][0][1] == 50000 and cur['decision']['data_at'].startswith(frame(203).index[-1].date().isoformat())
    ticks = db.all_rows('select * from paper_ticks order by seq')
    assert ticks[1]['data_at'] > ticks[0]['data_at'] and ticks[1]['decided_at'] >= ticks[0]['decided_at']
    # The decision at tick 1 is filled at tick 2's price, never at the price it saw.
    if ticks[0]['positions'].get('SPY'):
        assert ticks[1]['filled'].get('SPY') == ticks[0]['positions']['SPY']
        assert ticks[1]['prices']['SPY'] != ticks[0]['prices']['SPY']

    # Append-only: updates and deletes are refused by the database.
    import psycopg
    for sql in ('update paper_ticks set equity = 1', 'delete from paper_ticks'):
        with pytest.raises(psycopg.errors.RaiseException):
            db.run(sql)
    with pytest.raises(psycopg.errors.RaiseException):
        db.run('update deployments set version = 9')

    # Editing and republishing the strategy does not touch the running record.
    c.patch(f'/platform/strategies/{sid}', json={'script': script('(close * 0).astype(float)')}, headers=a)
    c.post(f'/platform/strategies/{sid}/publish', headers=a)
    bars['n'] = 204
    live.tick(dep['id'])
    pinned = db.one('select version, script from deployments where id = %s', (dep['id'],))
    assert pinned['version'] == 2 and 'rolling' in pinned['script']

    board = c.get('/platform/leaderboard', headers=r).json()
    assert board['items'][0]['strategy_id'] == sid and board['items'][0]['rank'] == 1
    assert c.get(f"/platform/live/{dep['id']}", headers=r).json()['metrics']['ticks'] == 4

    # Disconnect keeps the record; reconnecting starts a new one at the newest published version.
    stopped = c.delete(f'/platform/strategies/{sid}/live', headers=a).json()
    assert stopped['status'] == 'stopped' and stopped['metrics']['ticks'] == 4
    assert live.tick(dep['id'])['result'] == 'skipped'
    again = c.post(f'/platform/strategies/{sid}/live', json={}, headers=a).json()
    assert again['version'] == 3 and again['id'] != dep['id']
    view = c.get(f'/platform/strategies/{sid}/live', headers=a).json()
    assert view['current']['id'] == again['id'] and view['past'][0]['metrics']['ticks'] == 4
    assert c.get('/platform/leaderboard', headers=a).json()['items'][0]['deployment_id'] == again['id']

    # Unpublished strategies drop off the leaderboard and out of other members' view.
    c.post(f'/platform/strategies/{sid}/unpublish', headers=a)
    assert c.get('/platform/leaderboard', headers=r).json()['items'] == []
    assert c.get(f'/platform/strategies/{sid}/live', headers=r).status_code == 404


def test_limit_and_cron(client, monkeypatch):
    c, sent, bars, loads, dispatched = client
    monkeypatch.setattr(live, 'LIVE_LIMIT', 1)
    a = sign_in(c, sent, 'author@nyu.edu')
    s1, s2 = published(c, a, 'One'), published(c, a, 'Two')
    assert c.post(f'/platform/strategies/{s1}/live', json={}, headers=a).status_code == 201
    assert c.post(f'/platform/strategies/{s2}/live', json={}, headers=a).status_code == 429
    assert c.get('/platform/cron/live').status_code == 401
    out = c.get('/platform/cron/live', headers={'Authorization': 'Bearer cron-test'}).json()
    assert out['active'] == 1 and len(out['started']) == 1  # never checked yet, so due
    live.tick(out['started'][0])
    out = c.get('/platform/cron/live', headers={'Authorization': 'Bearer cron-test'}).json()
    assert out['started'] == []  # checked since the last daily boundary
