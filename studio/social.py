"""Slice 3: publishing strategies, member posts, comments, the feed and member pages.

Every route needs a signed-in member (web session or personal MCP token). The API decides who may do what and
says so on each item (can_edit, can_hide), so the web app and MCP tools never decide it themselves.
- A strategy's owner publishes and unpublishes it. Readers see the published version, never the live draft.
- Posts and comments belong to their author, who can edit and delete them.
- Board members (the TAMID board list) can hide any post or comment.
"""
import os
import time
import uuid
from datetime import datetime, timezone
import requests
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from studio import auth, db

router = APIRouter(prefix='/platform', tags=['Platform social'])
UUID = r'^[0-9a-fA-F-]{36}$'
HEADSHOTS = 'board-headshots'
BOARD_TTL = 600
_board = {'at': 0.0}


def iso(v):
    return v.isoformat() if hasattr(v, 'isoformat') else v


def clean(row):
    return {k: (str(v) if isinstance(v, uuid.UUID) else iso(v)) for k, v in row.items()}


# ---------------------------------------------------------------- board list and photos
def board_rows():
    url, key = os.getenv('TAMID_SUPABASE_URL'), os.getenv('TAMID_SUPABASE_SECRET_KEY')
    if not url or not key:
        return None
    r = requests.get(url.rstrip('/') + '/rest/v1/board_members', timeout=10,
                     headers={'apikey': key, 'Authorization': f'Bearer {key}'},
                     params={'select': 'id,email,headshot_file'})
    if r.status_code != 200:
        return None
    base = url.rstrip('/') + f'/storage/v1/object/public/{HEADSHOTS}/thumbnails/'
    return [{'email': (x.get('email') or '').strip().lower(),
             'photo_url': base + f"{x['id']}.jpg" if x.get('headshot_file') else None}
            for x in r.json() if x.get('email')]


def sync_board(force=False):
    """Copy the board flag and headshot onto members, at most every BOARD_TTL seconds per instance."""
    if not force and time.time() - _board['at'] < BOARD_TTL:
        return
    _board['at'] = time.time()
    try:
        rows = board_rows()
    except requests.RequestException:
        rows = None
    if rows is None:
        return
    emails = [x['email'] for x in rows]
    with db.connect() as c:
        c.execute('update members set is_board = false where is_board and not (lower(email) = any(%s))', (emails,))
        for x in rows:
            c.execute('update members set is_board = true, photo_url = coalesce(%s, photo_url) where lower(email) = %s',
                      (x['photo_url'], x['email']))


def viewer(member=Depends(auth.current_member)):
    sync_board()
    row = db.one('select is_board, photo_url from members where id = %s', (member['id'],))
    return {**member, **(row or {})}


def person(prefix='m'):
    return (f"{prefix}.id as author_id, {prefix}.first_name as author_first, {prefix}.last_name as author_last, "
            f"{prefix}.photo_url as author_photo, {prefix}.is_board as author_board")


def author(row):
    return {'id': str(row.pop('author_id')), 'first_name': row.pop('author_first'), 'last_name': row.pop('author_last'),
            'photo_url': row.pop('author_photo'), 'board': row.pop('author_board')}


# ---------------------------------------------------------------- backtest results (slice 2's runs table)
def latest_runs(strategy_ids):
    """Newest finished backtest per strategy, read from slice 2's `runs` table when it exists."""
    if not strategy_ids:
        return {}
    try:
        cols = {r['column_name'] for r in db.all_rows(
            "select column_name from information_schema.columns where table_name = 'runs' "
            "and table_schema = any(current_schemas(false))")}
        if not {'strategy_id', 'status', 'metrics'} <= cols:
            return {}
        order = 'finished_at desc nulls last' if 'finished_at' in cols else 'id desc'
        extra = ', strategy_version' if 'strategy_version' in cols else ''
        extra += ', finished_at' if 'finished_at' in cols else ''
        rows = db.all_rows(f"""select distinct on (strategy_id) id, strategy_id, metrics{extra} from runs
                               where strategy_id = any(%s) and status = 'done'
                               order by strategy_id, {order}""", (list(strategy_ids),))
        return {str(r['strategy_id']): clean(r) for r in rows}
    except Exception:  # slice 2 not deployed or a different shape: show strategies without results
        return {}


# ---------------------------------------------------------------- publishing
def owned(strategy_id, member):
    row = db.one('select * from strategies where id::text = %s and owner_id = %s', (strategy_id, member['id']))
    if not row:
        raise HTTPException(404, 'Strategy not found')
    return row


@router.post('/strategies/{strategy_id}/publish')
def publish(strategy_id: str, member=Depends(auth.current_member)):
    row = owned(strategy_id, member)
    db.run('insert into strategy_versions (strategy_id, version, script, params, data_spec, edited_by, origin) '
           "values (%s, %s, %s, %s, %s, %s, 'web') on conflict do nothing",
           (row['id'], row['version'], row['script'], db.Jsonb(row['params']), db.Jsonb(row['data_spec']), member['id']))
    row = db.one("""update strategies set status = 'published', published_version = version,
                    published_at = case when status = 'published' then published_at else now() end
                    where id = %s returning id, status, version, published_version, published_at""", (row['id'],))
    return clean(row)


@router.post('/strategies/{strategy_id}/unpublish')
def unpublish(strategy_id: str, member=Depends(auth.current_member)):
    row = owned(strategy_id, member)
    row = db.one("""update strategies set status = 'draft', published_at = null, published_version = null
                    where id = %s returning id, status, version, published_version, published_at""", (row['id'],))
    return clean(row)


STRATEGY_CARD = f"""s.id, s.name, s.summary, s.at_a_glance, s.published_version, s.published_at, s.owner_id,
    {person()},
    (select count(*) from comments c where c.strategy_id = s.id and c.deleted_at is null and c.hidden_at is null)
      as comment_count"""


def strategy_card(row, runs):
    row = clean(row)
    return {'kind': 'strategy', 'id': row['id'], 'at': row['published_at'], 'author': author(row),
            'strategy': {k: row[k] for k in ('id', 'name', 'summary', 'at_a_glance', 'published_version')},
            'backtest': runs.get(row['id']), 'comment_count': row['comment_count']}


@router.get('/published/{strategy_id}')
def published(strategy_id: str, member=Depends(viewer)):
    row = db.one(f"""select {STRATEGY_CARD}, s.thesis, s.source, s.source_text, v.script, v.params, v.data_spec,
                     v.created_at as version_at
                     from strategies s join members m on m.id = s.owner_id
                     join strategy_versions v on v.strategy_id = s.id and v.version = s.published_version
                     where s.id::text = %s and s.status = 'published'""", (strategy_id,))
    if not row:
        raise HTTPException(404, 'Published strategy not found')
    runs = latest_runs([row['id']])
    card = strategy_card(dict(row), runs)
    source = row['source'] or {}
    return {**card['strategy'], 'author': card['author'], 'published_at': iso(row['published_at']),
            'thesis': row['thesis'], 'script': row['script'], 'params': row['params'], 'data_spec': row['data_spec'],
            'one_pager': {'filename': source.get('filename'), 'kind': source.get('kind'), 'text': row['source_text']},
            'backtest': card['backtest'], 'is_owner': str(row['owner_id']) == str(member['id']),
            'comments': comments_for('strategy_id', row['id'], member)}


# ---------------------------------------------------------------- posts
POST_FIELDS = f"""p.id, p.body, p.created_at, p.edited_at, p.hidden_at, p.member_id, {person()},
    st.id as strategy_ref, st.name as strategy_name,
    (select count(*) from comments c where c.post_id = p.id and c.deleted_at is null and c.hidden_at is null)
      as comment_count"""
POST_FROM = """from posts p join members m on m.id = p.member_id
    left join strategies st on st.id = p.strategy_id and st.status = 'published'"""


def visible(prefix, member):
    return f"{prefix}.deleted_at is null" + ('' if member.get('is_board') else f" and {prefix}.hidden_at is null")


def post_card(row, member):
    row = clean(row)
    mine = row['member_id'] == str(member['id'])
    return {'kind': 'post', 'id': row['id'], 'at': row['created_at'], 'author': author(row), 'body': row['body'],
            'edited_at': row['edited_at'], 'hidden': row['hidden_at'] is not None,
            'strategy': {'id': row['strategy_ref'], 'name': row['strategy_name']} if row['strategy_ref'] else None,
            'comment_count': row['comment_count'], 'can_edit': mine, 'can_hide': bool(member.get('is_board'))}


def find_post(post_id, member):
    row = db.one(f"select {POST_FIELDS} {POST_FROM} where p.id::text = %s and {visible('p', member)}", (post_id,))
    if not row:
        raise HTTPException(404, 'Post not found')
    return row


class PostBody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    body: str = Field(min_length=1, max_length=4000)
    strategy_id: str | None = Field(None, pattern=UUID, description='A published strategy this post is about')


class PostPatch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    body: str = Field(min_length=1, max_length=4000)


def text(value):
    value = (value or '').strip()
    if not value:
        raise HTTPException(422, 'Write something first')
    return value


@router.post('/posts', status_code=201)
def create_post(body: PostBody, member=Depends(viewer)):
    if body.strategy_id and not db.one("select 1 from strategies where id::text = %s and status = 'published'",
                                       (body.strategy_id,)):
        raise HTTPException(422, 'Attach a published strategy')
    row = db.one('insert into posts (member_id, strategy_id, body) values (%s, %s, %s) returning id',
                 (member['id'], body.strategy_id, text(body.body)))
    return post_card(find_post(str(row['id']), member), member)


@router.get('/posts/{post_id}')
def get_post(post_id: str, member=Depends(viewer)):
    row = find_post(post_id, member)
    return {**post_card(row, member), 'comments': comments_for('post_id', row['id'], member)}


@router.patch('/posts/{post_id}')
def edit_post(post_id: str, body: PostPatch, member=Depends(viewer)):
    row = db.one('update posts set body = %s, edited_at = now() where id::text = %s and member_id = %s '
                 'and deleted_at is null returning id', (text(body.body), post_id, member['id']))
    if not row:
        raise HTTPException(404, 'Post not found')
    return post_card(find_post(post_id, member), member)


@router.delete('/posts/{post_id}')
def delete_post(post_id: str, member=Depends(viewer)):
    row = db.one('update posts set deleted_at = now() where id::text = %s and member_id = %s and deleted_at is null '
                 'returning id', (post_id, member['id']))
    if not row:
        raise HTTPException(404, 'Post not found')
    return {'deleted': True}


def board_only(member):
    if not member.get('is_board'):
        raise HTTPException(403, 'Only TAMID board members can hide')


def set_hidden(table, item_id, member, hide):
    board_only(member)
    row = db.one(f"""update {table} set hidden_at = {'now()' if hide else 'null'}, hidden_by = %s
                     where id::text = %s and deleted_at is null returning id, hidden_at""",
                 (member['id'] if hide else None, item_id))
    if not row:
        raise HTTPException(404, 'Not found')
    return {'id': str(row['id']), 'hidden': row['hidden_at'] is not None}


@router.post('/posts/{post_id}/hide')
def hide_post(post_id: str, member=Depends(viewer)):
    return set_hidden('posts', post_id, member, True)


@router.post('/posts/{post_id}/unhide')
def unhide_post(post_id: str, member=Depends(viewer)):
    return set_hidden('posts', post_id, member, False)


# ---------------------------------------------------------------- comments
class CommentBody(BaseModel):
    model_config = ConfigDict(extra='forbid')
    body: str = Field(min_length=1, max_length=2000)


def comments_for(column, item_id, member):
    rows = db.all_rows(f"""select c.id, c.body, c.created_at, c.edited_at, c.hidden_at, c.member_id, {person()}
                           from comments c join members m on m.id = c.member_id
                           where c.{column} = %s and {visible('c', member)} order by c.created_at""", (item_id,))
    out = []
    for r in rows:
        r = clean(r)
        out.append({'id': r['id'], 'author': author(r), 'body': r['body'], 'at': r['created_at'],
                    'edited_at': r['edited_at'], 'hidden': r['hidden_at'] is not None,
                    'can_edit': r['member_id'] == str(member['id']), 'can_hide': bool(member.get('is_board'))})
    return out


def add_comment(column, item_id, body, member):
    row = db.one(f'insert into comments ({column}, member_id, body) values (%s, %s, %s) returning id',
                 (item_id, member['id'], text(body.body)))
    return next(c for c in comments_for(column, item_id, member) if c['id'] == str(row['id']))


def published_id(strategy_id):
    row = db.one("select id from strategies where id::text = %s and status = 'published'", (strategy_id,))
    if not row:
        raise HTTPException(404, 'Published strategy not found')
    return row['id']


@router.get('/posts/{post_id}/comments')
def post_comments(post_id: str, member=Depends(viewer)):
    return comments_for('post_id', find_post(post_id, member)['id'], member)


@router.post('/posts/{post_id}/comments', status_code=201)
def comment_on_post(post_id: str, body: CommentBody, member=Depends(viewer)):
    return add_comment('post_id', find_post(post_id, member)['id'], body, member)


@router.get('/published/{strategy_id}/comments')
def strategy_comments(strategy_id: str, member=Depends(viewer)):
    return comments_for('strategy_id', published_id(strategy_id), member)


@router.post('/published/{strategy_id}/comments', status_code=201)
def comment_on_strategy(strategy_id: str, body: CommentBody, member=Depends(viewer)):
    return add_comment('strategy_id', published_id(strategy_id), body, member)


@router.patch('/comments/{comment_id}')
def edit_comment(comment_id: str, body: CommentBody, member=Depends(viewer)):
    row = db.one('update comments set body = %s, edited_at = now() where id::text = %s and member_id = %s '
                 'and deleted_at is null returning post_id, strategy_id', (text(body.body), comment_id, member['id']))
    if not row:
        raise HTTPException(404, 'Comment not found')
    column = 'post_id' if row['post_id'] else 'strategy_id'
    return next(c for c in comments_for(column, row[column], member) if c['id'] == comment_id)


@router.delete('/comments/{comment_id}')
def delete_comment(comment_id: str, member=Depends(viewer)):
    row = db.one('update comments set deleted_at = now() where id::text = %s and member_id = %s '
                 'and deleted_at is null returning id', (comment_id, member['id']))
    if not row:
        raise HTTPException(404, 'Comment not found')
    return {'deleted': True}


@router.post('/comments/{comment_id}/hide')
def hide_comment(comment_id: str, member=Depends(viewer)):
    return set_hidden('comments', comment_id, member, True)


@router.post('/comments/{comment_id}/unhide')
def unhide_comment(comment_id: str, member=Depends(viewer)):
    return set_hidden('comments', comment_id, member, False)


# ---------------------------------------------------------------- feed and member pages
def parse_cursor(cursor):
    if not cursor:
        return None
    try:
        return datetime.fromisoformat(cursor.replace('Z', '+00:00'))
    except ValueError:
        raise HTTPException(422, 'Bad cursor')


def feed_items(member, cursor=None, limit=30, author_id=None):
    before = parse_cursor(cursor) or datetime.now(timezone.utc)
    who_s = ' and s.owner_id::text = %s' if author_id else ''
    who_p = ' and p.member_id::text = %s' if author_id else ''
    extra = (author_id,) if author_id else ()
    strategies = db.all_rows(f"""select {STRATEGY_CARD} from strategies s join members m on m.id = s.owner_id
                                 where s.status = 'published' and s.published_at < %s{who_s}
                                 order by s.published_at desc limit %s""", (before, *extra, limit))
    posts = db.all_rows(f"""select {POST_FIELDS} {POST_FROM} where {visible('p', member)} and p.created_at < %s{who_p}
                            order by p.created_at desc limit %s""", (before, *extra, limit))
    runs = latest_runs([r['id'] for r in strategies])
    items = [strategy_card(dict(r), runs) for r in strategies] + [post_card(dict(r), member) for r in posts]
    items.sort(key=lambda x: x['at'], reverse=True)
    items = items[:limit]
    more = len(items) == limit
    return items, (items[-1]['at'] if more and items else None)


@router.get('/feed')
def feed(cursor: str | None = None, limit: int = Query(30, ge=1, le=100), member=Depends(viewer)):
    items, next_cursor = feed_items(member, cursor, limit)
    return {'items': items, 'next_cursor': next_cursor,
            'viewer': {'id': str(member['id']), 'is_board': bool(member.get('is_board')),
                       'photo_url': member.get('photo_url')}}


@router.get('/members/{member_id}')
def member_page(member_id: str, cursor: str | None = None, limit: int = Query(30, ge=1, le=100),
                member=Depends(viewer)):
    row = db.one('select id, first_name, last_name, semester, photo_url, is_board from members where id::text = %s',
                 (member_id,))
    if not row:
        raise HTTPException(404, 'Member not found')
    items, next_cursor = feed_items(member, cursor, limit, author_id=member_id)
    published_rows = db.all_rows(f"""select {STRATEGY_CARD} from strategies s join members m on m.id = s.owner_id
                                     where s.status = 'published' and s.owner_id::text = %s
                                     order by s.published_at desc""", (member_id,))
    runs = latest_runs([r['id'] for r in published_rows])
    return {'member': {**clean(row), 'board': row['is_board'], 'is_me': str(row['id']) == str(member['id'])},
            'strategies': [strategy_card(dict(r), runs) for r in published_rows],
            'posts': [x for x in items if x['kind'] == 'post'], 'next_cursor': next_cursor}
