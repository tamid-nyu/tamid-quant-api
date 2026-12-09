"""Member sign-in: only people on TAMID's member or board list (the TAMID site database),
on the platform's own access list (access_list table), or on the TAMID Quant list below.

Web: email -> 6-digit code (Gmail) -> session token (30 days).
MCP: a signed-in member creates a personal token; MCP clients send it as a bearer token.
Both token kinds resolve to the same member and pass the same route checks.
"""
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

# TAMID Quant team members who are not on the TAMID member or board lists. This repository is public,
# so an entry holds the SHA-256 of the lowercased, trimmed sign-in email, never the address itself.
QUANT_MEMBERS = (
    {'email_sha256': '35429da440cfad38b9cb3e926b3edf976ff54c93067e76c7d46c4004edfc8775',
     'first_name': 'Marcos', 'last_name': 'Garay', 'github': 'marcosfgaray', 'label': 'TAMID Quant'},
)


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


def quant_lookup(email):
    """Return the person if the email's hash is on the TAMID Quant list (QUANT_MEMBERS), else None."""
    h = digest(email.strip().lower())
    for x in QUANT_MEMBERS:
        if hmac.compare_digest(x['email_sha256'], h):
            return {'first_name': x['first_name'], 'last_name': x['last_name'], 'semester': x['label']}
    return None


def member_lookup(email):
    return access_list_lookup(email) or roster_lookup(email) or quant_lookup(email)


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
            'last_name': member['last_name'], 'semester': member['semester']}


def current_member(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if not credentials or not credentials.credentials.startswith('tq_'):
        raise HTTPException(401, 'Sign in as a TAMID member', headers={'WWW-Authenticate': 'Bearer'})
    row = db.one("""update tokens t set last_used_at = now() from members m
                    where t.token_hash = %s and t.member_id = m.id and t.revoked_at is null
                      and (t.expires_at is null or t.expires_at > now())
                    returning m.*, t.id as token_id, t.kind as token_kind""",
                 (digest(credentials.credentials),))
    if not row:
        raise HTTPException(401, 'Your sign-in expired', headers={'WWW-Authenticate': 'Bearer'})
    request.state.member = row
    return row
