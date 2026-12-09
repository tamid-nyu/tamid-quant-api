"""Platform routes: member sign-in, personal MCP tokens, and draft strategies written from one-pagers."""
import base64
import binascii
import json
import os
from typing import Any
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from studio import agent, auth, db, interface, mailer, onepager
from studio.db import Jsonb

router = APIRouter(prefix='/platform', tags=['Platform'])
DAILY_LIMIT = int(os.getenv('AGENT_DAILY_LIMIT', '10'))
LIST_FIELDS = 'id, name, status, summary, at_a_glance, agent_state, version, checks, created_at, updated_at'


def out(row):
    if row is None:
        return None
    return {k: (str(v) if k in ('id', 'owner_id') else v.isoformat() if hasattr(v, 'isoformat') else v)
            for k, v in row.items() if k not in ('source_text',)}


def origin(member):
    return 'mcp' if member['token_kind'] == 'mcp' else 'web'


# ---------------------------------------------------------------- sign-in
class CodeRequest(BaseModel):
    email: str = Field(max_length=254)


class VerifyRequest(BaseModel):
    email: str = Field(max_length=254)
    code: str = Field(max_length=12)


@router.post('/auth/code')
def auth_code(body: CodeRequest):
    def send(email, code, first):
        try:
            mailer.send_code(email, code, first)
        except mailer.MailUnavailable as e:
            raise HTTPException(503, str(e))
    return auth.request_code(body.email, send)


@router.post('/auth/verify')
def auth_verify(body: VerifyRequest):
    return auth.verify_code(body.email, body.code)


class PasswordSignIn(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=auth.PASSWORD_MAX)


class PasswordChange(BaseModel):
    current: str = Field('', max_length=auth.PASSWORD_MAX)
    new: str = Field(max_length=auth.PASSWORD_MAX)


@router.post('/auth/password')
def auth_password(body: PasswordSignIn):
    return auth.sign_in_password(body.email, body.password)


@router.post('/me/password')
def change_password(body: PasswordChange, member=Depends(auth.current_member)):
    return auth.change_password(member, body.current, body.new)


@router.get('/me')
def me(member=Depends(auth.current_member)):
    used = db.one("select count(*) as n from agent_runs where member_id = %s and status <> 'unavailable' "
                  "and created_at > now() - interval '1 day'", (member['id'],))['n']
    return {**auth.public(member), 'agent': {'daily_limit': DAILY_LIMIT, 'used_today': used}}


@router.post('/auth/sign-out')
def sign_out(member=Depends(auth.current_member)):
    db.run('update tokens set revoked_at = now() where id = %s', (member['token_id'],))
    return {'signed_out': True}


# ---------------------------------------------------------------- personal MCP tokens
class TokenRequest(BaseModel):
    name: str = Field('MCP client', min_length=1, max_length=60)


@router.get('/me/tokens')
def list_tokens(member=Depends(auth.current_member)):
    rows = db.all_rows("""select id, name, created_at, last_used_at from tokens
                          where member_id = %s and kind = 'mcp' and revoked_at is null order by created_at desc""",
                       (member['id'],))
    return [out(r) for r in rows]


@router.post('/me/tokens', status_code=201)
def create_token(body: TokenRequest, member=Depends(auth.current_member)):
    if member['token_kind'] != 'session':
        raise HTTPException(403, 'Create MCP tokens from the web app')
    token = auth.issue(member['id'], 'mcp', body.name.strip())
    row = db.one("select id, name, created_at from tokens where token_hash = %s", (auth.digest(token),))
    return {**out(row), 'token': token}


@router.delete('/me/tokens/{token_id}')
def revoke_token(token_id: str, member=Depends(auth.current_member)):
    row = db.one("""update tokens set revoked_at = now() where id::text = %s and member_id = %s and kind = 'mcp'
                    and revoked_at is null returning id""", (token_id, member['id']))
    if not row:
        raise HTTPException(404, 'Token not found')
    return {'revoked': True}


# ---------------------------------------------------------------- strategy interface
@router.get('/interface')
def script_interface():
    return interface.SPEC


# ---------------------------------------------------------------- strategies
def owned(strategy_id, member):
    row = db.one('select * from strategies where id::text = %s and owner_id = %s', (strategy_id, member['id']))
    if not row:
        raise HTTPException(404, 'Strategy not found')
    return row


def check_limit(member):
    used = db.one("select count(*) as n from agent_runs where member_id = %s and status <> 'unavailable' "
                  "and created_at > now() - interval '1 day'", (member['id'],))['n']
    if used >= DAILY_LIMIT:
        raise HTTPException(429, f'Daily limit reached: {DAILY_LIMIT} agent runs per member per day')


def run_agent(text, member, oidc):
    """Return (fields, state). Never raises for model problems: the draft is saved either way."""
    def trial(script, wall):
        from studio import backtests
        return backtests.trial(script, member['id'], oidc, wall)
    try:
        result = agent.write(text, oidc, trial=trial)
        state, err = 'done', None
    except agent.AgentUnavailable as e:
        result, state, err = None, 'unavailable', str(e)
    except (agent.AgentFailed, Exception) as e:  # noqa: B014 - any model/transport error keeps the draft
        result, state, err = None, 'failed', str(e)[:500]
    usage = (result or {}).get('usage', {})
    run = db.one('insert into agent_runs (member_id, model, status, input_tokens, output_tokens, ms, error) '
                 'values (%s, %s, %s, %s, %s, %s, %s) returning id',
           (member['id'], (result or {}).get('model') or agent.GATEWAY_MODEL,
            'ok' if state == 'done' else state, usage.get('input_tokens'), usage.get('output_tokens'),
            (result or {}).get('ms'), err))
    return result, state, run['id']


def template_fields():
    checks, spec, params = interface.check(interface.TEMPLATE)
    return {'script': interface.TEMPLATE, 'data_spec': spec, 'params': params, 'checks': checks, 'review': {},
            'summary': '', 'thesis': '', 'at_a_glance': {}, 'model': None}


async def read_one_pager(request: Request):
    """Accept multipart (file | text, name) or JSON {text | file_base64 + filename, name}."""
    ctype = request.headers.get('content-type', '')
    if ctype.startswith('multipart/form-data'):
        form = await request.form()
        upload, text, name = form.get('file'), form.get('text'), form.get('name')
        if upload is not None and hasattr(upload, 'read'):
            body = await upload.read()
            return onepager.extract(upload.filename, body), body, name
        return onepager.from_text(text), None, name
    try:
        data = json.loads(await request.body() or b'{}')
    except json.JSONDecodeError:
        raise HTTPException(422, 'Send multipart form data or JSON')
    if data.get('file_base64'):
        try:
            body = base64.b64decode(data['file_base64'], validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(422, 'file_base64 is not valid base64')
        return onepager.extract(data.get('filename') or 'one-pager', body), body, data.get('name')
    return onepager.from_text(data.get('text')), None, data.get('name')


def keep_file(member, source, body):
    if not body:
        return source
    try:
        from shared import storage
        path = f"platform/one-pagers/{member['id']}/{source['sha256']}.{source['kind']}"
        storage.put(path, body, content_type='application/octet-stream')
        return {**source, 'blob_path': path}
    except Exception:
        return source


@router.post('/strategies', status_code=201)
async def create_strategy(request: Request, member=Depends(auth.current_member)):
    try:
        (text, source), body, name = await read_one_pager(request)
    except onepager.OnePagerError as e:
        raise HTTPException(422, str(e))
    check_limit(member)
    source = keep_file(member, source, body)
    result, state, run_id = run_agent(text, member, request.headers.get('x-vercel-oidc-token'))
    fields = result or template_fields()
    title = (name or '').strip()[:120] or (result or {}).get('name') or source['filename'].rsplit('.', 1)[0][:120]
    row = db.one("""insert into strategies (owner_id, name, summary, thesis, at_a_glance, data_spec, params, script,
                    checks, review, source, source_text, agent_state, model)
                    values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) returning *""",
                 (member['id'], title, fields['summary'], fields['thesis'], Jsonb(fields['at_a_glance']),
                  Jsonb(fields['data_spec']), Jsonb(fields['params']), fields['script'], Jsonb(fields['checks']),
                  Jsonb(fields['review']), Jsonb(source), text, state, fields['model']))
    db.run('update agent_runs set strategy_id = %s where id = %s', (row['id'], run_id))
    db.run('insert into strategy_versions (strategy_id, version, script, params, data_spec, edited_by, origin) '
           'values (%s, 1, %s, %s, %s, %s, %s)',
           (row['id'], row['script'], Jsonb(row['params']), Jsonb(row['data_spec']), member['id'],
            'agent' if state == 'done' else 'template'))
    return out(row)


@router.post('/strategies/{strategy_id}/write')
def rewrite_strategy(strategy_id: str, request: Request, member=Depends(auth.current_member)):
    row = owned(strategy_id, member)
    check_limit(member)
    result, state, run_id = run_agent(row['source_text'], member, request.headers.get('x-vercel-oidc-token'))
    db.run('update agent_runs set strategy_id = %s where id = %s', (row['id'], run_id))
    if result is None:
        row = db.one('update strategies set agent_state = %s, updated_at = now() where id = %s returning *',
                     (state, row['id']))
        return out(row)
    row = db.one("""update strategies set summary = %s, thesis = %s, at_a_glance = %s, data_spec = %s, params = %s,
                    script = %s, checks = %s, review = %s, agent_state = 'done', model = %s, version = version + 1,
                    updated_at = now() where id = %s returning *""",
                 (result['summary'], result['thesis'], Jsonb(result['at_a_glance']), Jsonb(result['data_spec']),
                  Jsonb(result['params']), result['script'], Jsonb(result['checks']), Jsonb(result['review']),
                  result['model'], row['id']))
    save_version(row, member, 'agent')
    return out(row)


@router.get('/strategies')
def list_strategies(member=Depends(auth.current_member)):
    return [out(r) for r in db.all_rows(f'select {LIST_FIELDS} from strategies where owner_id = %s '
                                        'order by updated_at desc', (member['id'],))]


@router.get('/strategies/{strategy_id}')
def get_strategy(strategy_id: str, member=Depends(auth.current_member)):
    return out(owned(strategy_id, member))


@router.get('/strategies/{strategy_id}/source')
def get_source(strategy_id: str, member=Depends(auth.current_member)):
    row = owned(strategy_id, member)
    return {'source': row['source'], 'text': row['source_text']}


class StrategyPatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str | None = Field(None, min_length=1, max_length=120)
    summary: str | None = Field(None, max_length=300)
    thesis: str | None = Field(None, max_length=4000)
    script: str | None = Field(None, max_length=200_000)
    params: dict[str, Any] | None = None
    data_spec: list[dict[str, Any]] | None = None
    version: int | None = Field(None, description='Expected current version; a mismatch returns 409')


def save_version(row, member, how):
    db.run('insert into strategy_versions (strategy_id, version, script, params, data_spec, edited_by, origin) '
           'values (%s, %s, %s, %s, %s, %s, %s) on conflict do nothing',
           (row['id'], row['version'], row['script'], Jsonb(row['params']), Jsonb(row['data_spec']), member['id'], how))


@router.patch('/strategies/{strategy_id}')
def update_strategy(strategy_id: str, body: StrategyPatch, member=Depends(auth.current_member)):
    row = owned(strategy_id, member)
    if body.version is not None and body.version != row['version']:
        raise HTTPException(409, f"This strategy changed since version {body.version}; it is now version {row['version']}")
    script = body.script if body.script is not None else row['script']
    if body.data_spec is not None:
        script = interface.replace_literal(script, 'DATA', body.data_spec)
    if body.params is not None:
        script = interface.replace_literal(script, 'PARAMS', body.params)
    checks, spec, params = interface.check(script)
    changed_code = script != row['script']
    row = db.one("""update strategies set name = %s, summary = %s, thesis = %s, script = %s, checks = %s,
                    data_spec = %s, params = %s, version = version + %s, updated_at = now()
                    where id = %s returning *""",
                 (body.name or row['name'], row['summary'] if body.summary is None else body.summary,
                  row['thesis'] if body.thesis is None else body.thesis, script, Jsonb(checks),
                  Jsonb(spec if spec is not None else row['data_spec']),
                  Jsonb(params if params is not None else row['params']), int(changed_code), row['id']))
    if changed_code:
        save_version(row, member, origin(member))
    return out(row)


@router.get('/strategies/{strategy_id}/versions')
def versions(strategy_id: str, member=Depends(auth.current_member)):
    owned(strategy_id, member)
    rows = db.all_rows("""select v.version, v.origin, v.created_at, m.first_name, m.last_name from strategy_versions v
                          left join members m on m.id = v.edited_by where v.strategy_id::text = %s
                          order by v.version desc""", (strategy_id,))
    return [out(r) for r in rows]
