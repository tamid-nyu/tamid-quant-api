"""Slice 3 route tests (publish, posts, comments, feed, member pages) in a throwaway schema.

Skipped when TEST_DATABASE_URL is unset. The member list, board list, Gmail and the model are faked.
"""
import os
import secrets
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
BASE = os.getenv('TEST_DATABASE_URL')
pytestmark = pytest.mark.skipif(not BASE, reason='TEST_DATABASE_URL not set')


@pytest.fixture()
def client(monkeypatch):
    import psycopg
    from psycopg.conninfo import make_conninfo
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from studio import agent, auth, mailer, routes, social

    schema = 'test_' + secrets.token_hex(4)
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'create schema {schema}')
    monkeypatch.setenv('DATABASE_URL', make_conninfo(BASE, options=f'-c search_path={schema},public'))
    from studio import db
    db.migrate()

    roster = {e: {'first_name': e[0].upper(), 'last_name': 'X', 'semester': 'S26'}
              for e in ('author@nyu.edu', 'reader@nyu.edu', 'board@nyu.edu')}
    monkeypatch.setattr(auth, 'roster_lookup', lambda e: roster.get(e))
    sent = {}
    monkeypatch.setattr(mailer, 'send_code', lambda to, code, first='': sent.__setitem__(to, code))
    monkeypatch.setattr(agent, 'write', lambda *a, **k: (_ for _ in ()).throw(agent.AgentUnavailable('off')))
    monkeypatch.setattr(routes, 'keep_file', lambda member, source, body: source)
    monkeypatch.setattr(social, 'board_rows', lambda: [{'email': 'board@nyu.edu', 'photo_url': 'https://x/b.jpg'}])
    monkeypatch.setitem(social._board, 'at', 0.0)
    monkeypatch.setattr(social, 'BOARD_TTL', 0)
    app = FastAPI()
    app.include_router(routes.router)
    app.include_router(social.router)
    yield TestClient(app), sent
    with psycopg.connect(BASE, autocommit=True) as c:
        c.execute(f'drop schema {schema} cascade')


def sign_in(c, sent, email):
    assert c.post('/platform/auth/code', json={'email': email}).status_code == 200
    r = c.post('/platform/auth/verify', json={'email': email, 'code': sent[email]})
    return {'Authorization': 'Bearer ' + r.json()['token']}


def draft(c, h, name='Momentum'):
    r = c.post('/platform/strategies', headers=h, json={'text': 'A momentum idea on sector ETFs. ' * 10, 'name': name})
    assert r.status_code == 201, r.text
    return r.json()


def test_publish_shows_the_published_version_to_members(client):
    c, sent = client
    a, r = sign_in(c, sent, 'author@nyu.edu'), sign_in(c, sent, 'reader@nyu.edu')
    s = draft(c, a)
    assert c.get('/platform/feed').status_code == 401
    assert c.get(f"/platform/published/{s['id']}", headers=r).status_code == 404
    assert c.post(f"/platform/strategies/{s['id']}/publish", headers=r).status_code == 404

    p = c.post(f"/platform/strategies/{s['id']}/publish", headers=a).json()
    assert p['status'] == 'published' and p['published_version'] == 1
    c.patch(f"/platform/strategies/{s['id']}", headers=a, json={'params': {'lookback': 99}})

    v = c.get(f"/platform/published/{s['id']}", headers=r).json()
    assert v['published_version'] == 1 and v['params'] != {'lookback': 99} and v['is_owner'] is False
    assert 'momentum' in v['one_pager']['text'] and v['backtest'] is None
    feed = c.get('/platform/feed', headers=r).json()
    assert [(i['kind'], i['strategy']['name']) for i in feed['items']] == [('strategy', 'Momentum')]

    c.post(f"/platform/strategies/{s['id']}/publish", headers=a)
    assert c.get(f"/platform/published/{s['id']}", headers=r).json()['params'] == {'lookback': 99}
    c.post(f"/platform/strategies/{s['id']}/unpublish", headers=a)
    assert c.get(f"/platform/published/{s['id']}", headers=r).status_code == 404
    assert c.get('/platform/feed', headers=r).json()['items'] == []


def test_posts_comments_edit_delete_and_board_hide(client):
    c, sent = client
    a, r, b = (sign_in(c, sent, e) for e in ('author@nyu.edu', 'reader@nyu.edu', 'board@nyu.edu'))
    s = draft(c, a)
    assert c.post('/platform/posts', headers=a, json={'body': 'x', 'strategy_id': s['id']}).status_code == 422
    c.post(f"/platform/strategies/{s['id']}/publish", headers=a)
    post = c.post('/platform/posts', headers=a, json={'body': 'Sharpe holds out of sample https://x.io',
                                                      'strategy_id': s['id']}).json()
    assert post['strategy']['name'] == 'Momentum' and post['can_edit'] and not post['can_hide']
    assert c.post('/platform/posts', headers=a, json={'body': '   '}).status_code == 422

    assert c.patch(f"/platform/posts/{post['id']}", headers=r, json={'body': 'mine'}).status_code == 404
    assert c.patch(f"/platform/posts/{post['id']}", headers=a, json={'body': 'edited'}).json()['body'] == 'edited'
    com = c.post(f"/platform/posts/{post['id']}/comments", headers=r, json={'body': 'nice'}).json()
    assert com['author']['first_name'] == 'R' and com['can_edit']
    assert c.delete(f"/platform/comments/{com['id']}", headers=a).status_code == 404
    c.post(f"/platform/published/{s['id']}/comments", headers=r, json={'body': 'on the strategy'})
    assert [x['body'] for x in c.get(f"/platform/published/{s['id']}", headers=a).json()['comments']] == ['on the strategy']
    assert c.get(f"/platform/posts/{post['id']}", headers=a).json()['comment_count'] == 1

    assert c.post(f"/platform/posts/{post['id']}/hide", headers=r).status_code == 403
    feed_b = c.get('/platform/feed', headers=b).json()
    assert feed_b['viewer']['is_board'] and feed_b['viewer']['photo_url'] == 'https://x/b.jpg'
    assert c.post(f"/platform/posts/{post['id']}/hide", headers=b).json()['hidden'] is True
    assert [i['kind'] for i in c.get('/platform/feed', headers=r).json()['items']] == ['strategy']
    assert any(i['kind'] == 'post' and i['hidden'] for i in c.get('/platform/feed', headers=b).json()['items'])
    c.post(f"/platform/posts/{post['id']}/unhide", headers=b)
    assert c.post(f"/platform/comments/{com['id']}/hide", headers=b).json()['hidden'] is True
    assert c.get(f"/platform/posts/{post['id']}/comments", headers=r).json() == []

    page = c.get(f"/platform/members/{post['author']['id']}", headers=r).json()
    assert [x['strategy']['name'] for x in page['strategies']] == ['Momentum']
    assert [x['body'] for x in page['posts']] == ['edited'] and page['member']['is_me'] is False

    assert c.delete(f"/platform/posts/{post['id']}", headers=a).json() == {'deleted': True}
    assert c.get(f"/platform/posts/{post['id']}", headers=b).status_code == 404


def test_feed_pages_with_a_cursor(client):
    c, sent = client
    a = sign_in(c, sent, 'author@nyu.edu')
    for i in range(5):
        c.post('/platform/posts', headers=a, json={'body': f'post {i}'})
    first = c.get('/platform/feed?limit=3', headers=a).json()
    assert [i['body'] for i in first['items']] == ['post 4', 'post 3', 'post 2'] and first['next_cursor']
    rest = c.get('/platform/feed', headers=a, params={'limit': 3, 'cursor': first['next_cursor']}).json()
    assert [i['body'] for i in rest['items']] == ['post 1', 'post 0'] and rest['next_cursor'] is None
