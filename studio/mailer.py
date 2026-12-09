"""Sign-in code email, sent from the TAMID Google Workspace mailbox through the Gmail API.

Configuration: GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, GOOGLE_REFRESH_TOKEN (the TAMID account),
MAIL_FROM (display address). Access tokens are minted with the gmail.send scope only.
"""
import base64
import os
import time
from email.message import EmailMessage
import requests

SCOPE = 'https://www.googleapis.com/auth/gmail.send'
_cache = {'token': None, 'exp': 0}


class MailUnavailable(RuntimeError):
    pass


def _access_token():
    if _cache['token'] and time.time() < _cache['exp']:
        return _cache['token']
    cfg = [os.getenv(k) for k in ('GOOGLE_CLIENT_ID', 'GOOGLE_CLIENT_SECRET', 'GOOGLE_REFRESH_TOKEN')]
    if not all(cfg):
        raise MailUnavailable('Sign-in email is not configured')
    r = requests.post('https://oauth2.googleapis.com/token', timeout=20, data={
        'client_id': cfg[0], 'client_secret': cfg[1], 'refresh_token': cfg[2],
        'grant_type': 'refresh_token', 'scope': SCOPE})
    if r.status_code != 200:
        raise MailUnavailable(f'Google token exchange failed ({r.status_code})')
    body = r.json()
    _cache.update(token=body['access_token'], exp=time.time() + int(body.get('expires_in', 3600)) - 60)
    return _cache['token']


def build(to, code, first_name=''):
    msg = EmailMessage()
    msg['To'] = to
    msg['From'] = os.getenv('MAIL_FROM', 'TAMID Quant <nyu@tamidgroup.org>')
    msg['Subject'] = f'{code} is your TAMID Quant sign-in code'
    hello = f'Hi {first_name},' if first_name else 'Hi,'
    msg.set_content(f'{hello}\n\nYour TAMID Quant sign-in code is {code}. It expires in 10 minutes.\n\n'
                    'If you did not ask for it, ignore this email.\n\nTAMID Group at NYU')
    msg.add_alternative(
        f'<div style="font-family:IBM Plex Mono,Menlo,monospace;color:#111">'
        f'<p>{hello}</p><p>Your TAMID Quant sign-in code</p>'
        f'<p style="font-size:28px;letter-spacing:6px;font-weight:600">{code}</p>'
        f'<p style="color:#666">Expires in 10 minutes.</p></div>', subtype='html')
    return msg


def send_code(to, code, first_name=''):
    if os.getenv('AUTH_MAIL_DISABLED') == '1':
        return False
    raw = base64.urlsafe_b64encode(build(to, code, first_name).as_bytes()).decode()
    r = requests.post('https://gmail.googleapis.com/gmail/v1/users/me/messages/send', timeout=20,
                      headers={'Authorization': f'Bearer {_access_token()}'}, json={'raw': raw})
    if r.status_code >= 300:
        raise MailUnavailable(f'Gmail send failed ({r.status_code})')
    return True
