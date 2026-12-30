"""Keep credentials out of everything the llm-probes command prints or saves.

A provider may repeat the key in an error message, --extra-body may carry a gateway token, the address may
hold a password. The values are collected once and replaced wherever they appear. Requests are not changed.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit

HIDDEN = "<redacted>"
_NAME = re.compile(r"(?:key|token|secret|signature|credential|cookie|bearer)s?$|(?:sig|pwd|pass|jwt)$|(?:^|[_-])pin$"
                   r"|auth|passw|passphrase|secret|^headers$", re.I)
# Limits and counters: max_tokens, maxOutputTokens, budget_tokens. Every word of the name must be on the list,
# so auth_tokens or gateway_tokens is not one of them.
_LIMIT = re.compile(r"(?:(?:max|min|num|n|budget|limit|thinking|reasoning|prompt|completion|output|input|new|total|context"
                    r"|cached|response|generated|truncate)[_-]?)+tokens", re.I)
_known: set[str] = set()
# Too short or too ordinary to erase from the answers of the model («30»). Errors are cleaned of them as well.
_short: set[str] = set()


def _secret(name, value) -> bool:
    """A numeric max_tokens is a limit, not a secret, and it matters when two runs are compared."""
    return bool(_NAME.search(str(name))) and not (isinstance(value, (int, float)) and _LIMIT.fullmatch(str(name)))


def _values(x) -> list[str]:
    if isinstance(x, dict):
        return [s for v in x.values() for s in _values(v)]
    if isinstance(x, list):
        return [s for v in x for s in _values(v)]
    return [] if x is None or isinstance(x, bool) else [str(x)]


def _named_secrets(x) -> list[str]:
    """Values under a secret name at any depth."""
    if isinstance(x, dict):
        return [s for k, v in x.items() for s in (_values(v) if _secret(k, v) else _named_secrets(v))]
    return [s for v in x for s in _named_secrets(v)] if isinstance(x, list) else []


def learn(cfg: dict) -> None:
    """Remember the secrets of a connection. «none» is what a server without a key gets."""
    url = urlsplit(cfg.get("base_url") or "")
    found = [cfg.get("api_key") or "", unquote(url.password or ""), unquote(url.username or ""),
             *(v for k, v in parse_qsl(url.query) if _secret(k, v)), *_named_secrets(cfg.get("extra_body") or {})]
    for value in found:
        # «Bearer abc»: the token is a secret without the prefix too
        for part in (value, *value.split()):
            if part and part.lower() not in ("bearer", "basic", "none"):
                (_known if len(part) >= 6 and not part.isdigit() else _short).update((part, quote(part, safe="")))


def clean(x):
    """The same text, list or dict with every known secret replaced."""
    if isinstance(x, str):
        for value in sorted(_known, key=len, reverse=True):
            x = x.replace(value, HIDDEN)
        return x
    if isinstance(x, dict):
        return {clean(k): clean(v) for k, v in x.items()}
    return [clean(v) for v in x] if isinstance(x, (list, tuple)) else x


def error(x):
    """Text of an error, or anything else that is not an answer: short secrets are replaced too."""
    if isinstance(x, str):
        for value in sorted(_short, key=len, reverse=True):
            # one or two characters are looked for as a separate word, or no text would be left
            x = x.replace(value, HIDDEN) if len(value) > 2 else re.sub(rf"(?<!\w){re.escape(value)}(?!\w)", HIDDEN, x)
        return clean(x)
    if isinstance(x, dict):
        return {error(k): error(v) for k, v in x.items()}
    return [error(v) for v in x] if isinstance(x, (list, tuple)) else x


def public(x):
    """Settings for plan.json: values under secret names are hidden, the rest is kept for comparison."""
    if isinstance(x, dict):
        return {k: _hide(v) if _secret(k, v) else public(v) for k, v in x.items()}
    return [public(v) for v in x] if isinstance(x, list) else clean(x)


def _hide(x):
    if isinstance(x, dict):
        return {k: _hide(v) for k, v in x.items()}
    return [_hide(v) for v in x] if isinstance(x, list) else x if x is None or isinstance(x, bool) else HIDDEN


def address(url: str) -> str:
    """The endpoint with its port and without credentials: two servers on one host are different endpoints."""
    if not url:
        return ""
    u = urlsplit(url)
    query = urlencode([(k, HIDDEN if _secret(k, v) else v) for k, v in parse_qsl(u.query)], safe="<>")
    return clean(f"{u.scheme}://{u.netloc.rpartition('@')[2].lower()}{u.path.rstrip('/')}" + (f"?{query}" if query else ""))


def clean_error(exc: BaseException) -> BaseException:
    """The same exception without secrets in its text. Probes cut the message themselves, and a key cut in half
    would no longer be recognised afterwards."""
    if error(str(exc)) == str(exc) and error(repr(exc)) == repr(exc):
        return exc
    exc.args = tuple(error(a) for a in exc.args)
    for name, value in list(getattr(exc, "__dict__", {}).items()):
        if isinstance(value, (str, list, dict)):
            setattr(exc, name, error(value))
    if error(str(exc)) != str(exc):          # the text is built from something else
        text, cls = error(str(exc)), type(exc)
        exc.__class__ = type(cls.__name__, (cls,), {"__str__": lambda self: text, "__repr__": lambda self: text})
    return exc
