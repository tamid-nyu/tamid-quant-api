"""Slice 4: published strategies connected to live markets as paper portfolios. Paper only: no broker exists here.

Connect pins the published version: its script, params and DATA are copied into the deployment and never change
(a database trigger refuses it). A new version needs a new connection, which starts a new record.

A tick, run by the cron (and once at connect):
  1. refreshes the deployment's data through today (the same shared catalog as backtests);
  2. runs the pinned script in the same Vercel Sandbox and runner as backtests (no network, no secrets), in live
     mode, which reports the target on the newest bar, that bar's timestamp, and the newest observed prices;
  3. if the newest bar is not newer than the last tick's, records nothing;
  4. otherwise appends one row to paper_ticks:
       - marks the holdings from the last tick to these prices (prices observed after that decision),
       - fills the target decided at the last tick at these prices, paying fees and slippage as backtests do,
       - stores the new decision, which is filled at the NEXT tick's prices.
The record is append-only (a trigger refuses updates and deletes). Every number is chained from the previous
stored tick; nothing is recomputed or backfilled.

Cadence follows the data: daily data ticks once a day after the US close (22:00 UTC); intraday data (1m, 5m, 1h)
ticks every hour. The Vercel cron (GET /platform/cron/live, CRON_SECRET) runs hourly and wakes the due ones.
"""
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import requests
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from shared.auth import require_cron
from studio import auth, datasets, db, interface, sandbox
from studio.db import Jsonb

router = APIRouter(prefix='/platform', tags=['Platform: live paper trading'])
LIVE_LIMIT = int(os.getenv('LIVE_LIMIT', '3'))
DAILY_HOUR_UTC = int(os.getenv('LIVE_DAILY_HOUR_UTC', '22'))
INTRADAY = ('1m', '5m', '1h')
# A tick re-pulls its data unless another tick pulled the same request moments ago; an hourly tick must never
# reuse a pull from before the newest bar closed.
FRESH = timedelta(minutes=2)
LOCK = timedelta(seconds=sandbox.WALL_SECONDS + 240)
REQUIRED_CHECKS = ('syntax', 'imports', 'sandbox', 'entrypoint', 'data', 'params')
DEFAULTS = {'fee_bps': 1.0, 'slippage_bps': 5.0, 'max_leverage': 2.0, 'rebalance_band': 0.05}
DEP_FIELDS = ('id, strategy_id, version, member_id, settings, capital, cadence, status, started_at, stopped_at, '
              'last_tick_at, checked_at, last_error, last_error_at')
TICK_FIELDS = 'seq, decided_at, data_at, prices, price_at, filled, fees, held, target, equity, benchmark, positions'


def iso(v):
    return v.isoformat() if hasattr(v, 'isoformat') else v


def now():
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------- marks (pure; no member code)
def mark(prev, first, decision, settings, capital):
    """Next tick from the previous stored tick and this tick's sandbox decision.

    prev / first: the previous and the first stored ticks (None at the first tick).
    decision: {'data_at', 'weights', 'prices', 'price_at', 'symbols', 'kalshi'} from the runner's live mode.
    """
    prices = {s: float(p) for s, p in (decision.get('prices') or {}).items()}
    kalshi = set(decision.get('kalshi') or [])
    if prev is None:
        equity, held, target, filled, fees = float(capital), {}, {}, {}, 0.0
    else:
        equity = float(prev['equity'])
        held = {s: float(w) for s, w in (prev['held'] or {}).items()}
        old = prev['prices'] or {}
        # 1. Mark: holdings from the last tick earn the move from the last tick's prices to these.
        r = {s: (prices[s] / float(old[s]) - 1) if s in prices and float(old.get(s) or 0) > 0 else 0.0 for s in held}
        growth = 1 + sum(held[s] * r[s] for s in held)
        equity *= growth
        if equity <= 0:
            equity, held = 0.0, {}
        else:
            held = {s: held[s] * (1 + r[s]) / growth for s in held}
        # 2. Fill the target decided at the last tick, at these (later) prices.
        pending = {s: float(w) for s, w in (prev['positions'] or {}).items()}
        last_target = {s: float(w) for s, w in (prev['target'] or {}).items()}
        band = float(settings.get('rebalance_band', 0.05))
        cost = (float(settings.get('fee_bps', 1.0)) + float(settings.get('slippage_bps', 5.0))) / 1e4
        slip = float(settings.get('slippage_bps', 5.0)) / 1e4
        filled, fees, target = {}, 0.0, dict(last_target)
        for s in sorted(set(pending) | set(held) | set(last_target)):
            p = prices.get(s)
            if p is None or p <= 0 or equity <= 0:
                continue
            w, h, lt = pending.get(s, 0.0), held.get(s, 0.0), last_target.get(s, 0.0)
            target[s] = w
            if abs(w - lt) > 1e-9 or abs(w - h) > band:
                delta = w - h
                if abs(delta) > 1e-12:
                    rate = 0.07 * (1 - min(max(p if delta >= 0 else 1 - p, 0.0), 1.0)) + slip if s in kalshi else cost
                    fees += abs(delta) * equity * rate
                    filled[s] = round(delta, 6)
        if equity > 0:
            before = equity
            equity -= fees
            scale = before / equity if equity > 0 else 0.0
            held = {s: (pending.get(s, 0.0) if s in filled else held.get(s, 0.0) * scale)
                    for s in set(held) | set(filled)}
        held = {s: round(w, 8) for s, w in held.items() if abs(w) > 1e-9}
        target = {s: w for s, w in target.items() if abs(w) > 1e-9}
    base = (first or {}).get('prices') if first else prices
    pairs = [(prices[s], float(base[s])) for s in (base or {}) if s in prices and float(base[s]) > 0]
    benchmark = float(capital) * sum(p / b for p, b in pairs) / len(pairs) if pairs else None
    return {'data_at': decision['data_at'], 'prices': prices, 'price_at': decision.get('price_at') or {},
            'filled': filled, 'fees': round(fees, 6), 'held': held, 'target': target,
            'equity': round(equity, 6), 'benchmark': None if benchmark is None else round(benchmark, 6),
            'positions': {s: float(w) for s, w in (decision.get('weights') or {}).items()}}


def summary(dep, ticks):
    """Performance read straight off the stored ticks."""
    capital = float(dep['capital'])
    end = dep['stopped_at'] or now()
    days = max(0.0, (end - dep['started_at']).total_seconds() / 86400)
    if not ticks:
        return {'total_return': None, 'benchmark_return': None, 'max_drawdown': None, 'days_live': round(days, 2),
                'ticks': 0, 'equity': capital}
    peak, dd = -math.inf, 0.0
    for t in ticks:
        e = float(t['equity'])
        peak = max(peak, e)
        if peak > 0:
            dd = min(dd, e / peak - 1)
    last = ticks[-1]
    bench = last['benchmark']
    return {'total_return': float(last['equity']) / capital - 1,
            'benchmark_return': None if bench is None else float(bench) / capital - 1,
            'max_drawdown': dd, 'days_live': round(days, 2), 'ticks': len(ticks), 'equity': float(last['equity'])}


# ---------------------------------------------------------------- reading
def out_dep(row):
    return {k: (str(v) if k in ('id', 'strategy_id', 'member_id') else float(v) if k == 'capital' else iso(v))
            for k, v in row.items() if k not in ('data_spec', 'script', 'params', 'ticking_since')}


def out_tick(t):
    return {k: (float(v) if k in ('fees', 'equity', 'benchmark') and v is not None else iso(v)) for k, v in t.items()}


def ticks_of(dep_id, limit=None):
    rows = db.all_rows(f'select {TICK_FIELDS} from paper_ticks where deployment_id = %s order by seq', (dep_id,))
    return rows if limit is None else rows[-limit:]


def detail(dep, tick_limit=None):
    ticks = ticks_of(dep['id'])
    last = ticks[-1] if ticks else None
    capital = float(dep['capital'])
    peak, curve = -math.inf, []
    for t in ticks:
        e = float(t['equity'])
        peak = max(peak, e)
        curve.append([iso(t['decided_at']), round(e, 2), round(e / peak - 1, 6) if peak > 0 else 0.0,
                      None if t['benchmark'] is None else round(float(t['benchmark']), 2)])
    shown = ticks if tick_limit is None else ticks[-tick_limit:]
    return {**out_dep(dep), 'metrics': summary(dep, ticks), 'equity': curve,
            'decision': None if not last else {'data_at': iso(last['data_at']), 'decided_at': iso(last['decided_at']),
                                               'positions': last['positions'], 'prices': last['prices'],
                                               'price_at': last['price_at'], 'held': last['held']},
            'ticks': [out_tick(t) for t in reversed(shown)], 'capital': capital,
            'data': [{'name': d.get('name'), 'source': d.get('source'), 'symbols': d.get('symbols'),
                      'frequency': d.get('frequency'), 'tradable': bool(d.get('tradable'))}
                     for d in (dep.get('data_spec') or [])]}


def visible_strategy(strategy_id, member):
    row = db.one("""select id, owner_id, name, status, version, published_version from strategies
                    where id::text = %s and (owner_id = %s or status = 'published')""", (strategy_id, member['id']))
    if not row:
        raise HTTPException(404, 'Strategy not found')
    return row


def active_count(member_id):
    return db.one("select count(*) as n from deployments where member_id = %s and status = 'active'", (member_id,))['n']


@router.get('/strategies/{strategy_id}/live')
def strategy_live(strategy_id: str, ticks: int = 60, member=Depends(auth.current_member)):
    s = visible_strategy(strategy_id, member)
    owner = s['owner_id'] == member['id']
    rows = db.all_rows(f'select {DEP_FIELDS}, data_spec from deployments where strategy_id = %s '
                       'order by started_at desc', (s['id'],))
    current = rows[0] if rows else None
    past = []
    for r in rows[1:]:
        t = ticks_of(r['id'])
        past.append({**out_dep(r), 'metrics': summary(r, t)})
    active = current is not None and current['status'] == 'active'
    return {'strategy_id': str(s['id']), 'is_owner': owner, 'published_version': s['published_version'],
            'connected': active,
            'can_connect': owner and s['status'] == 'published' and not active,
            'limit': {'active': active_count(member['id']), 'max': LIVE_LIMIT} if owner else None,
            'current': detail(current, max(1, min(ticks, 500))) if current else None, 'past': past}


@router.get('/live/{deployment_id}')
def get_deployment(deployment_id: str, ticks: int = 500, member=Depends(auth.current_member)):
    dep = db.one(f"""select d.{DEP_FIELDS.replace(', ', ', d.')}, d.data_spec from deployments d
                     join strategies s on s.id = d.strategy_id
                     where d.id::text = %s and (d.member_id = %s or s.status = 'published')""",
                 (deployment_id, member['id']))
    if not dep:
        raise HTTPException(404, 'Live record not found')
    return detail(dep, max(1, min(ticks, 5000)))


@router.get('/leaderboard')
def leaderboard(member=Depends(auth.current_member)):
    rows = db.all_rows(f"""select d.{DEP_FIELDS.replace(', ', ', d.')}, s.name, s.published_version,
                              m.id as author_id, m.first_name, m.last_name, m.photo_url
                           from deployments d join strategies s on s.id = d.strategy_id
                           join members m on m.id = d.member_id
                           where d.status = 'active' and s.status = 'published'""")
    items = []
    for r in rows:
        ticks = db.all_rows('select equity, benchmark from paper_ticks where deployment_id = %s order by seq', (r['id'],))
        m = summary(r, ticks)
        items.append({'deployment_id': str(r['id']), 'strategy_id': str(r['strategy_id']), 'name': r['name'],
                      'version': r['version'], 'published_version': r['published_version'],
                      'started_at': iso(r['started_at']), 'last_tick_at': iso(r['last_tick_at']),
                      'cadence': r['cadence'], 'metrics': m, 'mine': r['member_id'] == member['id'],
                      'author': {'id': str(r['author_id']), 'first_name': r['first_name'],
                                 'last_name': r['last_name'], 'photo_url': r['photo_url']}})
    items.sort(key=lambda x: (x['metrics']['total_return'] is None, -(x['metrics']['total_return'] or 0),
                              -x['metrics']['days_live']))
    for i, x in enumerate(items, 1):
        x['rank'] = i
    return {'items': items, 'limit': {'active': active_count(member['id']), 'max': LIVE_LIMIT}}


# ---------------------------------------------------------------- connect / disconnect
class ConnectBody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    capital: float = Field(100_000.0, gt=0, le=1e9)


def self_url(request):
    if os.getenv('PLATFORM_SELF_URL'):
        return os.getenv('PLATFORM_SELF_URL').rstrip('/')
    if os.getenv('VERCEL_ENV') == 'production':
        return 'https://tamid-quant-api.vercel.app'
    return str(request.base_url).rstrip('/')


def dispatch(base, dep_id):
    """Start one tick on its own function invocation and return at once."""
    secret = os.getenv('CRON_SECRET')
    if not secret:
        return False
    try:
        requests.post(f'{base}/platform/live/{dep_id}/tick', timeout=2.5, headers={'Authorization': f'Bearer {secret}'})
    except requests.RequestException:
        pass
    return True


@router.post('/strategies/{strategy_id}/live', status_code=201)
def connect(strategy_id: str, request: Request, body: ConnectBody | None = None, member=Depends(auth.current_member)):
    s = db.one('select * from strategies where id::text = %s and owner_id = %s', (strategy_id, member['id']))
    if not s:
        raise HTTPException(404, 'Strategy not found')
    if s['status'] != 'published' or not s['published_version']:
        raise HTTPException(409, 'Publish the strategy before connecting it')
    v = db.one('select script, params, data_spec from strategy_versions where strategy_id = %s and version = %s',
               (s['id'], s['published_version']))
    if not v:
        raise HTTPException(409, f"Published version {s['published_version']} is missing; publish again")
    checks, spec, params = interface.check(v['script'])
    failing = [c['id'] for c in checks if c['id'] in REQUIRED_CHECKS and not c['ok']]
    if failing:
        raise HTTPException(422, f"Fix these checks in v{s['published_version']} before connecting: {', '.join(failing)}")
    spec = spec or v['data_spec'] or []
    if not any(d.get('tradable') for d in spec):
        raise HTTPException(422, 'Mark at least one DATA entry tradable')
    if active_count(member['id']) >= LIVE_LIMIT:
        raise HTTPException(429, f'Limit reached: {LIVE_LIMIT} connected strategies per member; disconnect one first')
    cadence = 'hour' if any(str(d.get('frequency')) in INTRADAY for d in spec if d.get('tradable')) else 'day'
    body = body or ConnectBody()
    try:
        dep = db.one(f"""insert into deployments (strategy_id, version, member_id, script, params, data_spec, settings,
                         capital, cadence) values (%s, %s, %s, %s, %s, %s, %s, %s, %s) returning {DEP_FIELDS}, data_spec""",
                     (s['id'], s['published_version'], member['id'], v['script'], Jsonb(params or v['params'] or {}),
                      Jsonb(spec), Jsonb(DEFAULTS), body.capital, cadence))
    except Exception as e:  # noqa: BLE001
        if 'deployments_one_active' in str(e):
            raise HTTPException(409, 'This strategy is already connected')
        raise
    dispatch(self_url(request), dep['id'])
    return detail(dep)


@router.delete('/strategies/{strategy_id}/live')
def disconnect(strategy_id: str, member=Depends(auth.current_member)):
    dep = db.one(f"""update deployments set status = 'stopped', stopped_at = now()
                     where strategy_id::text = %s and member_id = %s and status = 'active'
                     returning {DEP_FIELDS}, data_spec""", (strategy_id, member['id']))
    if not dep:
        raise HTTPException(404, 'This strategy is not connected')
    return detail(dep)


# ---------------------------------------------------------------- ticks
def boundary(cadence, at=None):
    """The most recent moment this cadence became due: the top of the hour, or today's (else yesterday's) 22:00 UTC."""
    at = at or now()
    if cadence == 'hour':
        return at.replace(minute=0, second=0, microsecond=0)
    b = at.replace(hour=DAILY_HOUR_UTC, minute=0, second=0, microsecond=0)
    return b if at >= b else b - timedelta(days=1)


def due(dep, at=None):
    return dep['status'] == 'active' and (dep['checked_at'] is None or dep['checked_at'] < boundary(dep['cadence'], at))


def current_frame(row, waits=(0, 5, 10, 20, 30)):
    """The stored frame for a just-pulled row. Blob storage can serve the previous object for up to a minute after
    an overwrite, so read until the frame reaches the row's last_at; a stale frame would hide the newest bar."""
    for wait in waits:
        time.sleep(wait)
        raw = datasets.read_frame(row)
        if row['last_at'] is None or datasets.decode(raw).index[-1] >= row['last_at']:
            return raw
    raise datasets.DataError(f"{row['name']}: storage still serves data older than {row['last_at']}")


def fresh_frames(dep):
    """Refresh each DATA entry through today (end removed), via the shared catalog. Returns (job_data, frames)."""
    job_data, frames = [], {}
    for d in dep['data_spec']:
        item = {**d, 'end': None}
        row = datasets.find(item)
        if not row or row['status'] != 'ready' or not row['pulled_at'] or now() - row['pulled_at'] > FRESH:
            row = datasets.pull(item, dep['member_id'], refresh=True)
        if row['status'] != 'ready':
            raise datasets.DataError(f"{d.get('name')}: {row['error'] or 'data is ' + row['status']}")
        file = f"{d['name']}.csv.gz"
        frames[file] = current_frame(row)
        job_data.append({'name': d['name'], 'file': file, 'source': row['source'], 'tradable': bool(d.get('tradable'))})
    return job_data, frames


def release(dep_id, **fields):
    sets = ', '.join([f'{k} = %s' for k in fields] + ['ticking_since = null'])
    db.run(f'update deployments set {sets} where id = %s', (*fields.values(), dep_id))


def tick(dep_id, oidc=None):
    """Run one tick for one deployment. Never raises; returns what happened."""
    dep = db.one("""update deployments set ticking_since = now() where id::text = %s and status = 'active'
                    and (ticking_since is null or ticking_since < now() - %s) returning *""", (dep_id, LOCK))
    if not dep:
        return {'id': dep_id, 'result': 'skipped'}
    try:
        job_data, frames = fresh_frames(dep)
        job = {**dep['settings'], 'mode': 'live', 'params': dep['params'], 'datasets': job_data,
               'run_id': f"live-{dep['id']}"}
        result, info = sandbox.run(job, dep['script'], frames, oidc)
        if not result.get('ok') or not result.get('live'):
            error = f"{result.get('stage') or 'sandbox'}: {result.get('error') or 'the tick failed'}"
            release(dep['id'], last_error=error[:600], last_error_at=now())
            return {'id': str(dep['id']), 'result': 'error', 'error': error}
        decision = result['live']
        if not decision.get('prices'):
            release(dep['id'], last_error='No prices for the tradable symbols', last_error_at=now())
            return {'id': str(dep['id']), 'result': 'error', 'error': 'no prices'}
        prev = db.one(f'select {TICK_FIELDS} from paper_ticks where deployment_id = %s order by seq desc limit 1',
                      (dep['id'],))
        data_at = datetime.fromisoformat(decision['data_at'])
        if prev and data_at <= prev['data_at']:
            release(dep['id'], checked_at=now(), last_error=None, last_error_at=None)
            return {'id': str(dep['id']), 'result': 'no new bar', 'data_at': decision['data_at']}
        first = db.one(f'select {TICK_FIELDS} from paper_ticks where deployment_id = %s and seq = 1', (dep['id'],))
        t = mark(prev, first, decision, dep['settings'], dep['capital'])
        seq = (prev['seq'] + 1) if prev else 1
        db.run("""insert into paper_ticks (deployment_id, seq, data_at, prices, price_at, filled, fees, held, target,
                  equity, benchmark, positions) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
               (dep['id'], seq, data_at, Jsonb(t['prices']), Jsonb(t['price_at']), Jsonb(t['filled']), t['fees'],
                Jsonb(t['held']), Jsonb(t['target']), t['equity'], t['benchmark'], Jsonb(t['positions'])))
        release(dep['id'], last_tick_at=now(), checked_at=now(), last_error=None, last_error_at=None)
        return {'id': str(dep['id']), 'result': 'tick', 'seq': seq, 'data_at': decision['data_at'],
                'equity': t['equity'], 'sandbox_ms': info.get('total_ms')}
    except Exception as e:  # noqa: BLE001 - a tick never leaves the deployment locked
        error = f'{type(e).__name__}: {str(e)[:400]}'
        try:
            release(dep['id'], last_error=error, last_error_at=now())
        except Exception:  # noqa: BLE001
            pass
        return {'id': str(dep['id']), 'result': 'error', 'error': error}


@router.post('/live/{deployment_id}/tick', dependencies=[Depends(require_cron)])
def tick_route(deployment_id: str, request: Request):
    return tick(deployment_id, request.headers.get('x-vercel-oidc-token'))


@router.get('/cron/live', dependencies=[Depends(require_cron)])
def cron(request: Request):
    """Vercel Cron, hourly: start a tick for every active deployment whose cadence is due."""
    at = now()
    rows = db.all_rows("""select id, status, cadence, checked_at from deployments where status = 'active'
                          and (ticking_since is null or ticking_since < now() - %s)""", (LOCK,))
    ids = [str(r['id']) for r in rows if due(r, at)]
    base = self_url(request)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: dispatch(base, i), ids))
    return {'at': at.isoformat(), 'active': len(rows), 'started': ids}
