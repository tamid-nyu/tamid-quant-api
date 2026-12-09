"""Route tests against a throwaway schema in a real Postgres (TEST_DATABASE_URL, unpooled).

Skipped when TEST_DATABASE_URL is unset. The member list, Gmail and the model are faked.
"""
import os
import secrets
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
BASE = os.getenv('TEST_DATABASE_URL')
pytestmark = pytest.mark.skipif(not BASE, reason='TEST_DATABASE_URL not set')
FIX = Path(__file__).with_name('fixtures')


@pytest.fixture()
def client(monkeypatch):
    import psycopg
    from psycopg.conninfo import make_conninfo
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from studio import agent, auth, interface, mailer, routes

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
    state = {'mode': 'ok'}

    def fake_write(text, oidc=None, post=None):
        if state['mode'] == 'unavailable':
            raise agent.AgentUnavailable('Free tier')
        checks, spec, params = interface.check(interface.TEMPLATE)
        return {'name': 'JEDI', 'summary': 'Political beta', 'thesis': 'Kalshi leads defense stocks',
                'at_a_glance': {'asset_class': 'US equities'}, 'script': interface.TEMPLATE, 'data_spec': spec,
                'params': params, 'checks': checks, 'review': {'missing': [], 'assumptions': ['x'], 'questions': []},
                'model': 'anthropic/claude-opus-5.5', 'usage': {'input_tokens': 1, 'output_tokens': 2}, 'ms': 5}
    monkeypatch.setattr(agent, 'write', fake_write)
    monkeypatch.setattr(routes, 'keep_file', lambda member, source, body: source)
    app = FastAPI()
    app.include_router(routes.router)
    yield TestClient(app), sent, state
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'drop schema {schema} cascade')


def sign_in(c, sent, email='member@nyu.edu'):
    assert c.post('/platform/auth/code', json={'email': email}).status_code == 200
    r = c.post('/platform/auth/verify', json={'email': email, 'code': sent[email]})
    assert r.status_code == 200, r.text
    return {'Authorization': 'Bearer ' + r.json()['token']}


def test_only_members_get_a_code(client):
    c, sent, _ = client
    r = c.post('/platform/auth/code', json={'email': 'stranger@gmail.com'})
    assert r.status_code == 403 and r.json()['detail']['code'] == 'not_member'
    assert sent == {}


def test_access_list_admits_someone_not_on_the_member_list(client):
    c, sent, _ = client
    from studio import db
    db.run("insert into access_list (email, first_name, last_name, label) values (%s, %s, %s, %s)",
           ('guest@nyu.edu', 'Gia', 'G', 'Quant'))
    headers = sign_in(c, sent, 'guest@nyu.edu')
    me = c.get('/platform/me', headers=headers)
    assert me.status_code == 200, me.text
    assert me.json()['first_name'] == 'Gia' and me.json()['semester'] == 'Quant'


def test_quant_list_admits_someone_not_on_the_member_list(client, monkeypatch):
    c, sent, _ = client
    from studio import auth
    email = 'quant.person@example.edu'
    assert c.post('/platform/auth/code', json={'email': email}).status_code == 403
    monkeypatch.setattr(auth, 'QUANT_MEMBERS', auth.QUANT_MEMBERS + (
        {'email_sha256': auth.digest(email), 'first_name': 'Quinn', 'last_name': 'Tester',
         'github': 'quinn-tester', 'label': 'TAMID Quant'},))
    assert all('@' not in str(v) for x in auth.QUANT_MEMBERS for v in x.values())
    assert c.post('/platform/auth/code', json={'email': '  Quant.Person@Example.edu '}).status_code == 200
    r = c.post('/platform/auth/verify', json={'email': email, 'code': sent[email]})
    assert r.status_code == 200
    assert r.json()['member']['first_name'] == 'Quinn' and r.json()['member']['semester'] == 'TAMID Quant'


def test_wrong_code_then_lockout(client):
    c, sent, _ = client
    c.post('/platform/auth/code', json={'email': 'member@nyu.edu'})
    for _ in range(5):
        assert c.post('/platform/auth/verify', json={'email': 'member@nyu.edu', 'code': '000000x'}).status_code == 401
    r = c.post('/platform/auth/verify', json={'email': 'member@nyu.edu', 'code': sent['member@nyu.edu']})
    assert r.status_code == 401


def test_strategy_lifecycle_and_ownership(client):
    c, sent, _ = client
    h = sign_in(c, sent)
    assert c.get('/platform/strategies').status_code == 401
    r = c.post('/platform/strategies', headers=h, files={'file': ('jedi.pdf', (FIX / 'jedi.pdf').read_bytes(), 'application/pdf')})
    assert r.status_code == 201, r.text
    s = r.json()
    assert s['name'] == 'JEDI' and s['agent_state'] == 'done' and s['version'] == 1 and s['status'] == 'draft'
    assert [x['id'] for x in c.get('/platform/strategies', headers=h).json()] == [s['id']]

    r = c.patch(f"/platform/strategies/{s['id']}", headers=h, json={'params': {'lookback': 63}, 'version': 1})
    assert r.status_code == 200 and r.json()['params'] == {'lookback': 63} and r.json()['version'] == 2
    assert c.patch(f"/platform/strategies/{s['id']}", headers=h, json={'name': 'x', 'version': 1}).status_code == 409
    r = c.patch(f"/platform/strategies/{s['id']}", headers=h, json={'script': 'import os\n'})
    assert r.status_code == 200 and not all(x['ok'] for x in r.json()['checks'])
    assert [v['version'] for v in c.get(f"/platform/strategies/{s['id']}/versions", headers=h).json()] == [3, 2, 1]
    assert 'JEDI' in c.get(f"/platform/strategies/{s['id']}/source", headers=h).json()['text']

    other = sign_in(c, sent, 'other@nyu.edu')
    assert c.get(f"/platform/strategies/{s['id']}", headers=other).status_code == 404
    assert c.patch(f"/platform/strategies/{s['id']}", headers=other, json={'name': 'mine'}).status_code == 404
    assert c.get('/platform/strategies', headers=other).json() == []


def test_draft_is_kept_when_the_model_is_unavailable(client):
    c, sent, state = client
    h = sign_in(c, sent)
    state['mode'] = 'unavailable'
    r = c.post('/platform/strategies', headers=h, json={'text': 'A momentum idea on sector ETFs. ' * 10, 'name': 'Momentum'})
    assert r.status_code == 201 and r.json()['agent_state'] == 'unavailable' and r.json()['name'] == 'Momentum'
    state['mode'] = 'ok'
    r = c.post(f"/platform/strategies/{r.json()['id']}/write", headers=h)
    assert r.json()['agent_state'] == 'done' and r.json()['version'] == 2
    assert c.get('/platform/me', headers=h).json()['agent']['used_today'] == 1


def test_mcp_tokens_act_as_the_member_and_can_be_revoked(client):
    c, sent, _ = client
    h = sign_in(c, sent)
    r = c.post('/platform/me/tokens', headers=h, json={'name': 'Claude'})
    assert r.status_code == 201
    t = {'Authorization': 'Bearer ' + r.json()['token']}
    assert c.get('/platform/me', headers=t).json()['email'] == 'member@nyu.edu'
    assert c.post('/platform/me/tokens', headers=t, json={'name': 'nested'}).status_code == 403
    assert c.delete(f"/platform/me/tokens/{r.json()['id']}", headers=h).json() == {'revoked': True}
    assert c.get('/platform/me', headers=t).status_code == 401
    c.post('/platform/auth/sign-out', headers=h)
    assert c.get('/platform/me', headers=h).status_code == 401
