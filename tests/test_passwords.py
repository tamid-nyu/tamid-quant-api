"""Password sign-in: hashing (no database) and routes against a throwaway schema (TEST_DATABASE_URL)."""
import os
import secrets
import sys
from datetime import timedelta
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import auth  # noqa: E402

BASE = os.getenv('TEST_DATABASE_URL')
needs_db = pytest.mark.skipif(not BASE, reason='TEST_DATABASE_URL not set')


def test_hash_is_scrypt_salted_and_checks():
    a, b = auth.hash_password('correct horse battery'), auth.hash_password('correct horse battery')
    assert a.startswith('scrypt$16384$8$1$') and a != b
    assert auth.check_password('correct horse battery', a)
    assert not auth.check_password('correct horse batterz', a)
    assert not auth.check_password('anything', None)
    assert not auth.check_password('anything', 'garbage')


def test_temp_password_shape():
    p = auth.temp_password()
    assert len(p) == 19 and p.count('-') == 3 and p != auth.temp_password()


@pytest.fixture()
def client(monkeypatch):
    import psycopg
    from psycopg.conninfo import make_conninfo
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from studio import mailer, routes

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
    app = FastAPI()
    app.include_router(routes.router)
    yield TestClient(app), sent, roster
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'drop schema {schema} cascade')


def code_sign_in(c, sent, email='member@nyu.edu'):
    assert c.post('/platform/auth/code', json={'email': email}).status_code == 200
    r = c.post('/platform/auth/verify', json={'email': email, 'code': sent[email]})
    assert r.status_code == 200, r.text
    return {'Authorization': 'Bearer ' + r.json()['token']}


def pw(c, password, email='member@nyu.edu'):
    return c.post('/platform/auth/password', json={'email': email, 'password': password})


def bearer(r):
    return {'Authorization': 'Bearer ' + r.json()['token']}


@needs_db
def test_temp_password_forces_change_then_works(client):
    c, sent, _ = client
    code_headers = code_sign_in(c, sent)
    temp = auth.set_temp_password('member@nyu.edu')
    from studio import db
    stored = db.one("select password_hash from members where email = 'member@nyu.edu'")['password_hash']
    assert temp not in stored and stored.startswith('scrypt$')

    r = pw(c, temp)
    assert r.status_code == 200, r.text
    assert r.json()['must_change'] is True
    h = bearer(r)
    me = c.get('/platform/me', headers=h)
    assert me.status_code == 200 and me.json()['must_change_password'] is True
    # Nothing else while the password is temporary.
    for method, path in (('get', '/platform/strategies'), ('get', '/platform/me/tokens'), ('post', '/platform/me/tokens')):
        r2 = getattr(c, method)(path, headers=h, **({'json': {}} if method == 'post' else {}))
        assert r2.status_code == 403 and r2.json()['detail']['code'] == 'must_change_password', (path, r2.text)
    # A code sign-in is not the temporary password and is not gated.
    assert c.get('/platform/strategies', headers=code_headers).status_code == 200

    assert c.post('/platform/me/password', headers=h, json={'current': temp, 'new': 'short'}).status_code == 422
    same = c.post('/platform/me/password', headers=h, json={'current': temp, 'new': temp})
    assert same.status_code == 422  # 19 characters, but the same as the current one
    assert c.post('/platform/me/password', headers=h, json={'current': 'wrong-wrong-wrong', 'new': 'a fresh long password'}).status_code == 403
    ok = c.post('/platform/me/password', headers=h, json={'current': temp, 'new': 'a fresh long password'})
    assert ok.status_code == 200 and ok.json()['member']['must_change_password'] is False
    # This session carries on; every other one (the code session) is revoked.
    assert c.get('/platform/strategies', headers=h).status_code == 200
    assert c.get('/platform/me', headers=code_headers).status_code == 401
    # Old password no longer works, the new one does, without must_change.
    assert pw(c, temp).status_code == 401
    r3 = pw(c, 'a fresh long password')
    assert r3.status_code == 200 and r3.json()['must_change'] is False
    assert c.get('/platform/strategies', headers=bearer(r3)).status_code == 200


@needs_db
def test_errors_are_generic(client):
    c, sent, _ = client
    code_sign_in(c, sent)  # member row, no password
    no_password = pw(c, 'whatever-password')
    unknown = pw(c, 'whatever-password', 'stranger@gmail.com')
    auth.set_temp_password('member@nyu.edu')
    wrong = pw(c, 'whatever-password')
    assert no_password.status_code == unknown.status_code == wrong.status_code == 401
    assert no_password.json() == unknown.json() == wrong.json()


@needs_db
def test_member_removed_from_list_cannot_sign_in(client):
    c, sent, roster = client
    code_sign_in(c, sent)
    temp = auth.set_temp_password('member@nyu.edu')
    roster.pop('member@nyu.edu')
    assert pw(c, temp).status_code == 401


@needs_db
def test_five_failures_lock_the_email(client):
    c, sent, _ = client
    code_sign_in(c, sent)
    temp = auth.set_temp_password('member@nyu.edu')
    codes = [pw(c, f'wrong-{i}-password').status_code for i in range(5)]
    assert codes == [401, 401, 401, 401, 429]
    # Locked: even the right password is refused, and nothing reveals whether it was right.
    r = pw(c, temp)
    assert r.status_code == 429 and r.json()['detail']['code'] == 'locked'
    # Unknown emails lock the same way.
    assert [pw(c, 'x' * 12, 'ghost@nyu.edu').status_code for _ in range(5)][-1] == 429
    # After the lock ends the right password works.
    from studio import db
    db.run("update password_locks set locked_until = now() - interval '1 second'")
    assert pw(c, temp).status_code == 200


@needs_db
def test_failures_outside_the_window_do_not_count(client):
    c, sent, _ = client
    code_sign_in(c, sent)
    temp = auth.set_temp_password('member@nyu.edu')
    for i in range(4):
        pw(c, f'wrong-{i}-password')
    from studio import db
    db.run("update password_failures set created_at = created_at - interval '16 minutes'")
    assert pw(c, 'wrong-again-password').status_code == 401
    assert pw(c, temp).status_code == 200
    assert auth.LOCK_WINDOW == timedelta(minutes=15)


@needs_db
def test_member_without_password_can_set_one_from_a_code_session(client):
    c, sent, _ = client
    h = code_sign_in(c, sent)
    assert c.get('/platform/me', headers=h).json()['has_password'] is False
    r = c.post('/platform/me/password', headers=h, json={'new': 'my own long password'})
    assert r.status_code == 200, r.text
    assert pw(c, 'my own long password').json()['must_change'] is False


@needs_db
def test_sign_out_allowed_while_must_change(client):
    c, sent, _ = client
    code_sign_in(c, sent)
    temp = auth.set_temp_password('member@nyu.edu')
    h = bearer(pw(c, temp))
    assert c.post('/platform/auth/sign-out', headers=h).status_code == 200
    assert c.get('/platform/me', headers=h).status_code == 401


def test_set_temp_password_script_needs_a_member(monkeypatch, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location('stp', Path(__file__).resolve().parents[1] / 'scripts' / 'set_temp_password.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(auth, 'set_temp_password', lambda e: 'abcd-efgh-jkmn-pqrs')
    assert mod.main(['x', 'member@nyu.edu']) == 0
    assert capsys.readouterr().out.strip() == 'abcd-efgh-jkmn-pqrs'

    def missing(e):
        raise LookupError('No member row')
    monkeypatch.setattr(auth, 'set_temp_password', missing)
    assert mod.main(['x', 'nobody@nyu.edu']) == 1
    assert mod.main(['x']) == 2
