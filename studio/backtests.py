"""Platform slice 2: the shared dataset catalog and sandboxed backtest runs.

Runs are asynchronous. POST .../runs stores a queued run and starts POST /platform/runs/{id}/execute
on a separate function invocation (as the same member), which pulls any missing data, runs the
script in a Vercel Sandbox and stores the result. Clients poll GET /platform/runs/{id}.
"""
import os
from datetime import datetime, timedelta, timezone
from typing import Any
import requests
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from studio import auth, datasets, db, interface, sandbox
from studio.db import Jsonb
from studio.routes import owned

router = APIRouter(prefix='/platform', tags=['Platform: data and backtests'])
RUN_DAILY_LIMIT = int(os.getenv('RUN_DAILY_LIMIT', '40'))
PULL_DAILY_LIMIT = int(os.getenv('PULL_DAILY_LIMIT', '80'))
REQUIRED_CHECKS = ('syntax', 'imports', 'sandbox', 'entrypoint', 'data', 'params')
RUN_LIST = ('id, strategy_id, strategy_version, status, stage, error, metrics, period, settings, params, sources, '
            'created_at, started_at, finished_at, ms')
DEFAULTS = {'fee_bps': 1.0, 'slippage_bps': 5.0, 'capital': 100_000.0, 'max_leverage': 2.0}
STUCK = timedelta(seconds=sandbox.WALL_SECONDS + 200)


def iso(v):
    return v.isoformat() if hasattr(v, 'isoformat') else v


def out_run(row):
    if row is None:
        return None
    return {k: (str(v) if k in ('id', 'strategy_id', 'member_id') else
                [str(x) for x in v] if k == 'dataset_ids' else iso(v)) for k, v in row.items() if k != 'script'}


# ---------------------------------------------------------------- catalog
class DataRequest(BaseModel):
    model_config = ConfigDict(extra='ignore')
    source: str = Field(max_length=20)
    symbols: list[str] = Field(min_length=1, max_length=datasets.MAX_SYMBOLS)
    fields: list[str] = Field(min_length=1, max_length=20)
    frequency: str = Field('1d', max_length=8)
    start: str = Field(max_length=10)
    end: str | None = Field(None, max_length=10)
    refresh: bool = False


def pull_allowed(member):
    n = db.one("select count(*) as n from datasets where pulled_by = %s and pulled_at > now() - interval '1 day'",
               (member['id'],))['n']
    if n >= PULL_DAILY_LIMIT:
        raise HTTPException(429, f'Daily limit reached: {PULL_DAILY_LIMIT} dataset pulls per member per day')


def uploads():
    try:
        from shared.uploads import list_uploads
        items = list_uploads()
    except Exception:  # noqa: BLE001 - the catalog still lists everything else
        return []
    rows = []
    for u in items:
        cols = [c['name'] for c in u.get('columns', [])]
        rows.append({'id': u['id'], 'name': u.get('name') or u['id'], 'origin': 'upload', 'source': 'upload',
                     'symbols': [u['id']], 'fields': cols[:40], 'frequency': 'event', 'rows': u.get('rows'),
                     'status': 'ready', 'first_at': None, 'last_at': None, 'bytes': None,
                     'pulled_at': u.get('version'), 'request': {'source': 'upload', 'symbols': [u['id']]}})
    return rows


@router.get('/datasets')
def list_datasets(member=Depends(auth.current_member)):
    rows = db.all_rows(f'select {datasets.FIELDS} from datasets order by pulled_at desc nulls last limit 500')
    pulled = [{**datasets.out(r), 'origin': 'pulled'} for r in rows]
    return pulled + datasets.lab_rows() + uploads()


@router.get('/datasets/{dataset_id}')
def get_dataset(dataset_id: str, member=Depends(auth.current_member)):
    lab = datasets.lab_detail(dataset_id)
    if lab:
        return lab
    row = db.one(f'select {datasets.FIELDS}, blob_path from datasets where id::text = %s', (dataset_id,))
    if not row:
        raise HTTPException(404, 'Dataset not found')
    value = {**datasets.out(row), 'origin': 'pulled'}
    if row['status'] == 'ready' and row['blob_path']:
        try:
            value['sample'] = datasets.sample(datasets.decode(datasets.read_frame(row)))
        except Exception as e:  # noqa: BLE001
            value['sample_error'] = str(e)[:200]
    return value


@router.post('/datasets')
def pull_dataset(body: DataRequest, member=Depends(auth.current_member)):
    pull_allowed(member)
    try:
        row = datasets.pull(body.model_dump(exclude={'refresh'}), member['id'], refresh=body.refresh)
    except datasets.DataError as e:
        raise HTTPException(422, str(e))
    return {**datasets.out(row), 'origin': 'pulled'}


def unresolved(strategy, d, row):
    """Symbols of a DATA entry the agent could not find at their source, while that entry has no data.

    Each comes with up to three real candidates to swap in. Editing the symbol away clears it."""
    if row and row['status'] == 'ready':
        return []
    symbols = set(d.get('symbols') or [])
    return [u for u in ((strategy.get('review') or {}).get('unresolved') or [])
            if u.get('name') == d.get('name') and (u.get('symbol') is None or u.get('symbol') in symbols)]


def data_status(strategy):
    items = []
    for d in strategy['data_spec'] or []:
        row = datasets.find(d)
        items.append({'name': d.get('name'), 'source': d.get('source'), 'symbols': d.get('symbols'),
                      'frequency': d.get('frequency'), 'tradable': bool(d.get('tradable')),
                      'dataset': datasets.out(row) if row else None,
                      'stale': bool(row and datasets.stale(row)),
                      'unresolved': unresolved(strategy, d, row)})
    return items


@router.get('/strategies/{strategy_id}/data')
def strategy_data(strategy_id: str, member=Depends(auth.current_member)):
    return data_status(owned(strategy_id, member))


class PullBody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    refresh: bool = False


@router.post('/strategies/{strategy_id}/data')
def pull_strategy_data(strategy_id: str, body: PullBody | None = None, member=Depends(auth.current_member)):
    s = owned(strategy_id, member)
    if interface.validate_data(s['data_spec']):
        raise HTTPException(422, 'Fix the DATA block first: ' + '; '.join(interface.validate_data(s['data_spec'])[:3]))
    pull_allowed(member)
    for d in s['data_spec']:
        try:
            datasets.pull(d, member['id'], refresh=bool(body and body.refresh))
        except datasets.DataError:
            pass
    return data_status(s)


# ---------------------------------------------------------------- runs
class RunBody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    params: dict[str, Any] | None = None
    start: str | None = Field(None, pattern=r'^\d{4}-\d{2}-\d{2}$')
    end: str | None = Field(None, pattern=r'^\d{4}-\d{2}-\d{2}$')
    fee_bps: float | None = Field(None, ge=0, le=500)
    slippage_bps: float | None = Field(None, ge=0, le=500)
    capital: float | None = Field(None, gt=0, le=1e12)
    max_leverage: float | None = Field(None, gt=0, le=10)


def dispatch(request: Request, run_id):
    """Start the run on its own function invocation, as the same member, and return at once."""
    base = (os.getenv('PLATFORM_SELF_URL') or str(request.base_url)).rstrip('/')
    try:
        requests.post(f'{base}/platform/runs/{run_id}/execute', timeout=2.5,
                      headers={'Authorization': request.headers.get('authorization', '')})
    except requests.RequestException:
        pass


@router.post('/strategies/{strategy_id}/runs', status_code=202)
def create_run(strategy_id: str, request: Request, body: RunBody | None = None, member=Depends(auth.current_member)):
    s = owned(strategy_id, member)
    body = body or RunBody()
    failing = [c['id'] for c in s['checks'] if c['id'] in REQUIRED_CHECKS and not c['ok']]
    if failing:
        raise HTTPException(422, f"Fix these checks before running: {', '.join(failing)}")
    used = db.one("select count(*) as n from runs where member_id = %s and created_at > now() - interval '1 day'",
                  (member['id'],))['n']
    if used >= RUN_DAILY_LIMIT:
        raise HTTPException(429, f'Daily limit reached: {RUN_DAILY_LIMIT} backtests per member per day')
    if body.start and body.end and body.start > body.end:
        raise HTTPException(422, 'start is after end')
    params = {**(s['params'] or {}), **(body.params or {})}
    problems = interface.validate_params(params)
    if problems:
        raise HTTPException(422, '; '.join(problems[:3]))
    settings = {**DEFAULTS, **{k: v for k, v in body.model_dump(exclude={'params'}).items() if v is not None}}
    row = db.one(f"""insert into runs (strategy_id, strategy_version, member_id, script, params, settings)
                     values (%s, %s, %s, %s, %s, %s) returning {RUN_LIST}""",
                 (s['id'], s['version'], member['id'], s['script'], Jsonb(params), Jsonb(settings)))
    dispatch(request, row['id'])
    return out_run(row)


def finish(run_id, **fields):
    sets = ', '.join(f'{k} = %s' for k in fields)
    values = [Jsonb(v) if isinstance(v, (dict, list)) else v for v in fields.values()]
    return db.one(f"""update runs set {sets}, finished_at = now(),
                      ms = (extract(epoch from now() - coalesce(started_at, created_at)) * 1000)::int
                      where id = %s returning *""", (*values, run_id))


class DataFailed(Exception):
    pass


def gather(spec, member_id):
    """Pull every DATA entry. Returns (rows, sources, frames, job datasets); raises DataFailed."""
    rows, sources, frames, job_data = [], [], {}, []
    for d in spec:
        try:
            row = datasets.pull(d, member_id)
        except datasets.DataError as e:
            raise DataFailed(f"{d.get('name')}: {e}")
        if row['status'] != 'ready':
            raise DataFailed(f"{d.get('name')}: {row['error'] or 'data is ' + row['status']}")
        rows.append(row)
        sources.append({'name': d['name'], 'source': row['source'], 'symbols': row['symbols'],
                        'fields': row['fields'], 'frequency': row['frequency'], 'dataset_id': str(row['id']),
                        'first_at': iso(row['first_at']), 'last_at': iso(row['last_at']),
                        'pulled_at': iso(row['pulled_at']), 'rows': row['rows']})
        file = f"{d['name']}.csv.gz"
        frames[file] = datasets.read_frame(row)
        job_data.append({'name': d['name'], 'file': file, 'source': row['source'], 'tradable': bool(d.get('tradable'))})
    return rows, sources, frames, job_data


def trial(script, member_id, oidc=None, wall=60):
    """A dry run of a script on its real data, for the strategy agent: the runner's result dict."""
    _, spec, params = interface.check(script)
    try:
        _, _, frames, job_data = gather(spec or [], member_id)
    except DataFailed as e:
        return {'ok': False, 'stage': 'data', 'error': str(e)}
    job = {**DEFAULTS, 'params': params or {}, 'datasets': job_data, 'run_id': 'agent-trial'}
    return sandbox.run(job, script, frames, oidc, wall=wall)[0]


def execute(run, strategy, member, oidc):
    """Pull the data, run the script in the sandbox, store the result. Never raises."""
    try:
        spec = interface.check(run['script'])[1] or []
        try:
            rows, sources, frames, job_data = gather(spec, member['id'])
        except DataFailed as e:
            return finish(run['id'], status='failed', stage='data', error=str(e))
        db.run('update runs set dataset_ids = %s, sources = %s, stage = %s where id = %s',
               ([r['id'] for r in rows], Jsonb(sources), 'sandbox', run['id']))
        job = {**run['settings'], 'params': run['params'], 'datasets': job_data, 'run_id': str(run['id'])}
        result, info = sandbox.run(job, run['script'], frames, oidc)
        if not result.get('ok'):
            return finish(run['id'], status='failed', stage=result.get('stage') or 'sandbox',
                          error=result.get('error') or 'The run failed', detail=result.get('detail'), sandbox=info)
        return finish(run['id'], status='done', stage='done', metrics=result['metrics'], equity=result['equity'],
                      trades=result['trades'], positions=result['positions'], period=result['period'],
                      log=result.get('log') or None, sandbox={**info, 'runner_ms': result.get('runner_ms')})
    except sandbox.SandboxUnavailable as e:
        return finish(run['id'], status='failed', stage='sandbox', error=str(e))
    except Exception as e:  # noqa: BLE001 - a run never stays 'running' because of an API error
        return finish(run['id'], status='failed', stage='api', error=f'{type(e).__name__}: {str(e)[:300]}')


@router.post('/runs/{run_id}/execute')
def execute_run(run_id: str, request: Request, member=Depends(auth.current_member)):
    run = db.one("""update runs set status = 'running', stage = 'data', started_at = now()
                    where id::text = %s and member_id = %s and status = 'queued' returning *""", (run_id, member['id']))
    if not run:
        current = db.one(f'select {RUN_LIST} from runs where id::text = %s and member_id = %s', (run_id, member['id']))
        if not current:
            raise HTTPException(404, 'Run not found')
        return out_run(current)
    strategy = db.one('select * from strategies where id = %s', (run['strategy_id'],))
    row = execute(run, strategy, member, request.headers.get('x-vercel-oidc-token'))
    return out_run({k: row[k] for k in RUN_LIST.split(', ')} if row else None)


def unstick(row, request=None):
    """A run whose execution never started is restarted; one that outlived every limit is failed."""
    age = datetime.now(timezone.utc) - (row['started_at'] or row['created_at'])
    if row['status'] == 'queued' and age > timedelta(seconds=20) and request is not None:
        dispatch(request, row['id'])
    if row['status'] in ('queued', 'running') and age > STUCK:
        return finish(row['id'], status='failed', stage='limits', error='The run did not finish in time')
    return row


@router.get('/runs/{run_id}')
def get_run(run_id: str, request: Request, member=Depends(auth.current_member)):
    row = db.one('select * from runs where id::text = %s and member_id = %s', (run_id, member['id']))
    if not row:
        raise HTTPException(404, 'Run not found')
    return out_run(unstick(row, request))


@router.get('/strategies/{strategy_id}/runs')
def list_runs(strategy_id: str, member=Depends(auth.current_member)):
    owned(strategy_id, member)
    rows = db.all_rows(f'select {RUN_LIST} from runs where strategy_id::text = %s and member_id = %s '
                       'order by created_at desc limit 50', (strategy_id, member['id']))
    return [out_run(unstick(r) if r['status'] in ('queued', 'running') else r) for r in rows]
