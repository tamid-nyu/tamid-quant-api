"""Member sign-in: only people on TAMID's member or board list (the TAMID site database),
or on the platform's own access list (access_list table).

Web: email -> 6-digit code (Gmail) -> session token (30 days), or email + password -> the same session token.
A temporary password (scripts/set_temp_password.py) must be changed on first use: until then its session may
only read /platform/me, change the password and sign out.
MCP: a signed-in member creates a personal token; MCP clients send it as a bearer token.
Both token kinds resolve to the same member and pass the same route checks.
"""
import base64
import hashlib
import hmac
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
import requests
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from studio import db

bearer = HTTPBearer(auto_error=False)
EMAIL_RE = re.compile(r'^[^@\s]{1,64}@[^@\s]{1,190}\.[a-z]{2,}$', re.I)
CODE_TTL = timedelta(minutes=10)
SESSION_TTL = timedelta(days=30)
CODES_PER_HOUR = 5
MAX_ATTEMPTS = 5
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 14, 8, 1
PASSWORD_MIN = 12
PASSWORD_MAX = 256
LOCK_FAILURES = 5
LOCK_WINDOW = timedelta(minutes=15)
LOCK_FOR = timedelta(minutes=15)
TEMP_TOKEN_NAME = 'web-password-temp'
# Paths a session from a temporary password may call (after the /api prefix is stripped).
MUST_CHANGE_PATHS = ('/platform/me', '/platform/me/password', '/platform/auth/sign-out')
BAD_PASSWORD = 'That email and password do not match'


def now():
    return datetime.now(timezone.utc)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def normalize(email):
    email = (email or '').strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, 'Enter a valid email address')
    return email


def roster_lookup(email):
    """Return {first_name, last_name, semester} if email is on the TAMID member or board list, else None."""
    url, key = os.getenv('TAMID_SUPABASE_URL'), os.getenv('TAMID_SUPABASE_SECRET_KEY')
    if not url or not key:
        raise HTTPException(503, 'Member list is not configured')
    headers = {'apikey': key, 'Authorization': f'Bearer {key}'}
    base = url.rstrip('/') + '/rest/v1/'
    pattern = email.replace('\\', '').replace('*', '')
    for table, select in (('members', 'first_name,last_name,semester,email'), ('board_members', 'full_name,position,email')):
        r = requests.get(base + table, headers=headers, timeout=15,
                         params={'select': select, 'email': f'ilike.{pattern}'})
        if r.status_code != 200:
            raise HTTPException(503, 'Member list is unavailable')
        rows = [x for x in r.json() if (x.get('email') or '').strip().lower() == email]
        if rows:
            x = rows[-1]
            if table == 'board_members':
                first, _, last = (x.get('full_name') or '').partition(' ')
                return {'first_name': first, 'last_name': last, 'semester': x.get('position')}
            return {k: x.get(k) for k in ('first_name', 'last_name', 'semester')}
    return None


def access_list_lookup(email):
    """Return the person if a board member added this email to the platform's own access list, else None."""
    row = db.one('select first_name, last_name, label from access_list where email = %s', (email,))
    if not row:
        return None
    return {'first_name': row['first_name'], 'last_name': row['last_name'], 'semester': row['label']}


def member_lookup(email):
    return access_list_lookup(email) or roster_lookup(email)


def request_code(email, send):
    email = normalize(email)
    person = member_lookup(email)
    if person is None:
        raise HTTPException(403, {'code': 'not_member', 'message': 'This email is not on the TAMID member list'})
    recent = db.one("select count(*) as n from sign_in_codes where email = %s and created_at > now() - interval '1 hour'",
                    (email,))['n']
    if recent >= CODES_PER_HOUR:
        raise HTTPException(429, 'Too many codes requested; wait an hour')
    code = f'{secrets.randbelow(1_000_000):06d}'
    db.run('insert into sign_in_codes (email, code_hash, expires_at) values (%s, %s, %s)',
           (email, digest(email + ':' + code), now() + CODE_TTL))
    db.run("""insert into members (email, first_name, last_name, semester) values (%s, %s, %s, %s)
              on conflict (email) do update set first_name = excluded.first_name, last_name = excluded.last_name,
              semester = excluded.semester""",
           (email, person['first_name'], person['last_name'], person['semester']))
    send(email, code, person['first_name'] or '')
    return {'sent': True, 'email': email}


def verify_code(email, code):
    email = normalize(email)
    code = re.sub(r'\D', '', code or '')
    row = db.one("""select id, code_hash, attempts from sign_in_codes
                    where email = %s and used_at is null and expires_at > now() order by created_at desc limit 1""",
                 (email,))
    if not row or row['attempts'] >= MAX_ATTEMPTS:
        raise HTTPException(401, 'The code expired; request a new one')
    if not hmac.compare_digest(row['code_hash'], digest(email + ':' + code)):
        db.run('update sign_in_codes set attempts = attempts + 1 where id = %s', (row['id'],))
        raise HTTPException(401, 'That code is not right')
    db.run('update sign_in_codes set used_at = now() where id = %s', (row['id'],))
    member = db.one('update members set last_seen_at = now() where email = %s returning *', (email,))
    token = issue(member['id'], 'session', 'web', now() + SESSION_TTL)
    return {'token': token, 'member': public(member)}


def issue(member_id, kind, name, expires_at=None):
    token = 'tq_' + secrets.token_urlsafe(32)
    db.run('insert into tokens (member_id, kind, name, token_hash, expires_at) values (%s, %s, %s, %s, %s)',
           (member_id, kind, name, digest(token), expires_at))
    return token


def public(member):
    return {'id': str(member['id']), 'email': member['email'], 'first_name': member['first_name'],
            'last_name': member['last_name'], 'semester': member['semester'],
            'has_password': bool(member.get('password_hash')),
            'must_change_password': bool(member.get('must_change_password'))}


# ---------------------------------------------------------------- passwords
def hash_password(password):
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32)
    b64 = lambda b: base64.b64encode(b).decode()
    return f'scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${b64(salt)}${b64(key)}'


DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def check_password(password, stored):
    """Constant-time check. A missing hash is checked against a dummy so timing does not show who has one."""
    try:
        _, n, r, p, salt, key = (stored or DUMMY_HASH).split('$')
        got = hashlib.scrypt((password or '').encode(), salt=base64.b64decode(salt), n=int(n), r=int(r),
                             p=int(p), dklen=len(base64.b64decode(key)))
        return hmac.compare_digest(got, base64.b64decode(key)) and stored is not None
    except (ValueError, TypeError):
        return False


def temp_password():
    # 4 groups of 4 from an alphabet without look-alikes: about 80 bits, easy to type from a chat message.
    alphabet = 'abcdefghjkmnpqrstuvwxyzACDEFGHJKLMNPQRTUVWXY34679'
    return '-'.join(''.join(secrets.choice(alphabet) for _ in range(4)) for _ in range(4))


def set_temp_password(email):
    """Give an existing member a random temporary password. Returns the plaintext; only its hash is stored."""
    email = normalize(email)
    password = temp_password()
    row = db.one("""update members set password_hash = %s, password_set_at = now(), must_change_password = true
                    where email = %s returning id""", (hash_password(password), email))
    if not row:
        raise LookupError(f'No member row for {email}; they must sign in once by code first')
    db.run("delete from password_locks where email = %s", (email,))
    return password


def locked(email):
    return db.one('select 1 as x from password_locks where email = %s and locked_until > now()', (email,)) is not None


def record_failure(email):
    db.run('insert into password_failures (email) values (%s)', (email,))
    n = db.one('select count(*) as n from password_failures where email = %s and created_at > %s',
               (email, now() - LOCK_WINDOW))['n']
    if n >= LOCK_FAILURES:
        db.run("""insert into password_locks (email, locked_until) values (%s, %s)
                  on conflict (email) do update set locked_until = excluded.locked_until""",
               (email, now() + LOCK_FOR))
        db.run('delete from password_failures where email = %s', (email,))


def too_many():
    return HTTPException(429, {'code': 'locked', 'message': 'Too many tries; wait 15 minutes'})


def sign_in_password(email, password):
    email = normalize(email)
    if locked(email):
        raise too_many()
    member = db.one('select * from members where email = %s', (email,))
    ok = check_password(password or '', member['password_hash'] if member else None)
    if ok and member_lookup(email) is None:
        ok = False
    if not ok:
        record_failure(email)
        if locked(email):
            raise too_many()
        raise HTTPException(401, {'code': 'bad_password', 'message': BAD_PASSWORD})
    db.run('delete from password_failures where email = %s', (email,))
    member = db.one('update members set last_seen_at = now() where id = %s returning *', (member['id'],))
    must = bool(member['must_change_password'])
    token = issue(member['id'], 'session', TEMP_TOKEN_NAME if must else 'web-password', now() + SESSION_TTL)
    return {'token': token, 'member': public(member), 'must_change': must}


def change_password(member, current, new):
    new = new or ''
    if len(new) < PASSWORD_MIN or len(new) > PASSWORD_MAX:
        raise HTTPException(422, {'code': 'too_short', 'message': f'Use at least {PASSWORD_MIN} characters'})
    if member.get('password_hash'):
        if not check_password(current or '', member['password_hash']):
            raise HTTPException(403, {'code': 'bad_password', 'message': 'The current password is not right'})
        if hmac.compare_digest((current or '').encode(), new.encode()):
            raise HTTPException(422, {'code': 'same_password', 'message': 'Pick a password different from the current one'})
    elif member['token_kind'] != 'session':
        raise HTTPException(403, 'Set a password from the web app')
    db.run("""update members set password_hash = %s, password_set_at = now(), must_change_password = false
              where id = %s""", (hash_password(new), member['id']))
    # Every other sign-in of this member ends; this one carries on as an ordinary session.
    db.run('update tokens set revoked_at = now() where member_id = %s and id <> %s and revoked_at is null',
           (member['id'], member['token_id']))
    db.run("update tokens set name = 'web-password' where id = %s and name = %s", (member['token_id'], TEMP_TOKEN_NAME))
    row = db.one('select * from members where id = %s', (member['id'],))
    return {'changed': True, 'member': public(row)}


def current_member(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if not credentials or not credentials.credentials.startswith('tq_'):
        raise HTTPException(401, 'Sign in as a TAMID member', headers={'WWW-Authenticate': 'Bearer'})
    row = db.one("""update tokens t set last_used_at = now() from members m
                    where t.token_hash = %s and t.member_id = m.id and t.revoked_at is null
                      and (t.expires_at is null or t.expires_at > now())
                    returning m.*, t.id as token_id, t.kind as token_kind, t.name as token_name""",
                 (digest(credentials.credentials),))
    if not row:
        raise HTTPException(401, 'Your sign-in expired', headers={'WWW-Authenticate': 'Bearer'})
    if row['must_change_password'] and row['token_name'] == TEMP_TOKEN_NAME:
        path = request.scope.get('path', '').rstrip('/')
        if path.startswith('/api/'):
            path = path[4:]
        if path not in MUST_CHANGE_PATHS:
            raise HTTPException(403, {'code': 'must_change_password', 'message': 'Set a new password first'})
    request.state.member = row
    return row
