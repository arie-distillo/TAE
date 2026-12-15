"""
core/auth.py — HTTP basic auth for a deployed TAE.

Off unless TAE_AUTH_USER and TAE_AUTH_PASSWORD are both set, so the laptop run is
unchanged.  Once the browser has the credentials it sends them on every same-origin
request (HTMX polling, fetch(), HLS.js segments), so one check covers all routes.
"""

from __future__ import annotations

import base64
import binascii
import secrets

from starlette.responses import Response

# Routes answered without credentials: the platform health check.
OPEN_PATHS = frozenset({"/healthz"})


def credentials_ok(header: str | None, user: str, password: str) -> bool:
    """True when an Authorization header carries exactly user:password."""
    if not header or not header.startswith("Basic "):
        return False
    try:
        raw = base64.b64decode(header[6:].strip(), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return False
    u, sep, p = raw.partition(":")
    if not sep:
        return False
    # compare both, always, so the timing does not tell which one was wrong
    ok_u = secrets.compare_digest(u.encode(), user.encode())
    ok_p = secrets.compare_digest(p.encode(), password.encode())
    return ok_u and ok_p


def make_auth_check(user: str, password: str):
    """A FastHTML Beforeware function, or None when auth is off."""
    if not (user and password):
        return None

    def _check(req, sess=None):
        if req.url.path in OPEN_PATHS:
            return None
        if credentials_ok(req.headers.get("authorization"), user, password):
            return None
        return Response("Authentication required", status_code=401,
                        headers={"WWW-Authenticate": 'Basic realm="TAE", charset="UTF-8"'})

    return _check
