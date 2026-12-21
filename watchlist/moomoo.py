"""Mirror the watchlist into a moomoo custom watchlist group (moomoo OpenAPI, AppKey auth). Watchlist only: no trading.

Env: MOOMOO_APP_KEY (AppKey ID), MOOMOO_PRIVATE_KEY (PEM private key, Ed25519 or RSA), MOOMOO_GROUP (default "Squeeze").
The group must already exist in the moomoo app (Watchlist -> new group).
python -m watchlist.moomoo SYM1 SYM2 ...   # manual test
"""
import base64, hashlib, json, os, sys, time, uuid
from urllib.parse import urlencode
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding

HOST = 'https://webapi.moomoo.com'


def _key():
    pem = os.environ['MOOMOO_PRIVATE_KEY'].replace('\\n', '\n').strip().encode()
    return serialization.load_pem_private_key(pem, password=None)


def _call(method, path, params=None, body=None, offset_ms=0):
    q = urlencode(params or {})
    raw = json.dumps(body, separators=(',', ':')).encode() if body is not None else b''
    ts = str(int(time.time() * 1000) + offset_ms)
    msg = '\n'.join([ts, method, path, q, hashlib.sha256(raw).hexdigest() if raw else '']).encode()
    k = _key()
    sig = k.sign(msg) if isinstance(k, ed25519.Ed25519PrivateKey) else k.sign(msg, padding.PKCS1v15(), hashes.SHA256())
    h = {'X-Api-Key': os.environ['MOOMOO_APP_KEY'], 'X-Timestamp': ts, 'X-Nonce': uuid.uuid4().hex,
         'Authorization': base64.b64encode(sig).decode()}
    if raw:
        h['Content-Type'] = 'application/json'
    r = requests.request(method, HOST + path + ('?' + q if q else ''), headers=h, data=raw or None, timeout=30)
    js = r.json() if r.content else {}
    if r.status_code != 200 or js.get('ret_code', 0) != 0:
        raise RuntimeError(f'moomoo {path}: HTTP {r.status_code} {js.get("ret_code")} {js.get("ret_msg") or js}')
    return js.get('data') or {}


def _offset():
    """Server clock offset (requests must be within 5 s of moomoo's clock)."""
    try:
        t0 = time.time() * 1000
        st = float(requests.get(HOST + '/api/v1.0/server-time', timeout=10).json()['server_time_ms'])
        return int(st - (t0 + time.time() * 1000) / 2)
    except Exception:
        return 0


def sync(symbols, group=None):
    group = group or os.environ.get('MOOMOO_GROUP') or 'Squeeze'
    off = _offset()
    want = [f'US.{s}' for s in dict.fromkeys(symbols)]
    have = [x['code'] for x in _call('GET', '/api/v1.0/quote/user-security', {'group_name': group}, offset_ms=off).get('security_list', [])]
    out = [c for c in have if c not in want]
    add = [c for c in want if c not in have]
    if out:
        _call('POST', '/api/v1.0/quote/modify-user-security', body={'group_name': group, 'op': 'MOVE_OUT', 'code_list': out}, offset_ms=off)
    if add:
        try:
            _call('POST', '/api/v1.0/quote/modify-user-security', body={'group_name': group, 'op': 'ADD', 'code_list': add}, offset_ms=off)
        except RuntimeError:          # one unknown ticker fails the whole batch: add one at a time
            for c in add:
                try:
                    _call('POST', '/api/v1.0/quote/modify-user-security', body={'group_name': group, 'op': 'ADD', 'code_list': [c]}, offset_ms=off)
                except RuntimeError as e:
                    print('moomoo skip', c, e)
    return f'moomoo group "{group}": {len(add)} added, {len(out)} removed, now {len(want)} tickers'


if __name__ == '__main__':
    print(sync(sys.argv[1:]))
