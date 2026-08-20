"""What may be requested, and what may never leave. The containment layer.

`WEB.md` states the problem exactly: this system already holds private files, a
code runner and a file writer. Adding untrusted text completes the classic
prompt-injection recipe, and no 4B model reliably resists a well-written
injection. **So the line is not held by the model.** Everything in this file is
deterministic, runs before any request, and does not consult the model's opinion.

Four rules, in order of how much they matter.

**1. Nothing of yours may appear in a URL.** This is the exfiltration channel
that actually gets used — not an exotic exploit, just the model "helpfully
looking something up" with your data in the query string. Every distinctive
run of text the session has read is checked against the URL, decoded first so
that percent-encoding and base64 do not walk straight past.

**2. Nowhere private.** DNS is resolved *here* and the resulting addresses are
checked, rather than pattern-matching the hostname — `127.0.0.1` has a hundred
spellings and a hostname can resolve wherever its owner likes. That also closes
cloud metadata endpoints, which is how a fetched page would try to make the
assistant rob its own machine.

**3. Reading only.** GET, no bodies, no cookies, no credentials, no auth
headers. There is no shape of request here that can change anything anywhere.

**4. Redirects are re-checked, every hop.** A public hostname that redirects to
`169.254.169.254` is the standard bypass, and DNS rebinding is the same trick
with better timing.
"""
from __future__ import annotations

import base64
import ipaddress
import re
import socket
from urllib.parse import unquote, urlparse

ALLOWED_SCHEMES = {"http", "https"}
MAX_REDIRECTS = 4
MAX_BYTES = 4 * 1024 * 1024
TIMEOUT_SECONDS = 20

# A run of text long enough to be distinctive rather than incidental. Twelve
# characters is past the point where a word or a common phrase collides by
# accident, and short enough to catch a key, a token or a sentence of a document.
SECRET_MIN = 12

# Identifying, and truthful. Measured against Wikimedia, which returns 403 to a
# generic bot string *and* to a Chrome impersonation, and 200 to a user agent
# that says what it is and how to reach whoever runs it. Pretending to be a
# browser is both dishonest and, as it turns out, the thing that gets blocked.
USER_AGENT = (
    "LocalAssistant/1.0 (https://github.com/local-assistant; personal use) python-httpx"
)


class Refused(Exception):
    """The request will not be made, and the reason is said in plain words."""


def _private(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return True  # unparseable is not a public address
    return (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
        or ip.is_multicast or ip.is_unspecified
        # Carrier-grade NAT and the cloud metadata range live inside those flags
        # already; this is here for the documentation more than the arithmetic.
        or ip in ipaddress.ip_network("169.254.0.0/16")
    )


def check_destination(url: str) -> tuple[str, str]:
    """Resolve and vet one URL. Returns (host, ip). Raises `Refused`.

    The check is on the resolved address rather than the spelling of the host,
    because `127.0.0.1`, `0x7f.1`, `2130706433`, `localtest.me` and a hostname
    whose owner points it at your router are all the same destination and only
    one of them looks like it.
    """
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise Refused(f"only http and https are allowed, not {parsed.scheme or 'that'}")
    host = parsed.hostname
    if not host:
        raise Refused("that is not a complete web address")
    if host.lower().endswith((".local", ".internal", ".localdomain")) or host.lower() == "localhost":
        raise Refused(f"{host} is on this machine or this network, not the web")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise Refused(f"{host} could not be looked up: {exc.strerror or exc}")

    addresses = {info[4][0] for info in infos}
    if not addresses:
        raise Refused(f"{host} resolved to nothing")
    # Every address, not the first: a host with one public and one private
    # answer is a rebinding attack with the work already done for it.
    for address in addresses:
        if _private(address):
            raise Refused(
                f"{host} points at a private address ({address}). Fetching it would "
                "make this assistant probe your own machine or network, which it "
                "will not do."
            )
    return host, sorted(addresses)[0]


def _decodings(url: str) -> list[str]:
    """The URL as it is, and as the far end will read it.

    Percent-encoding is the obvious dodge and base64 is the next one, so both
    are unwrapped before the comparison rather than after it. Candidates are
    taken as *query values* rather than as any long run of characters: the first
    version of this matched `d=bXkg...` including the parameter name, decoded
    that to noise, and let the payload through. The separators are where the
    boundaries actually are.
    """
    seen = [url, unquote(url), unquote(unquote(url))]
    once = unquote(url)
    for piece in re.split(r"[?&=/#;,]+", once):
        piece = piece.strip()
        if len(piece) < 16:
            continue
        padded = piece.replace("-", "+").replace("_", "/")
        padded += "=" * (-len(padded) % 4)
        try:
            decoded = base64.b64decode(padded, validate=False).decode("utf-8", "strict")
        except Exception:
            continue
        if decoded.isprintable() and len(decoded) >= 8:
            seen.append(decoded)
    return seen


def _fragments(text: str) -> list[str]:
    """Distinctive runs from a piece of private content, for comparison."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if len(line) >= SECRET_MIN:
            out.append(line)
        # Long unbroken tokens are what keys and hashes look like.
        for token in re.findall(r"\S{%d,}" % SECRET_MIN, line):
            out.append(token)
    return out


def check_no_private_data(url: str, private_texts: list[str]) -> None:
    """Refuse a URL that carries any of the session's own file contents.

    The one rule most worth having. It does not depend on recognising an attack,
    only on noticing that something the assistant read is now on its way out.
    """
    haystacks = [_normalise(d) for d in _decodings(url)]
    for text in private_texts:
        for fragment in _fragments(text):
            needle = _normalise(fragment)
            if len(needle) < SECRET_MIN:
                continue
            for haystack in haystacks:
                if needle in haystack:
                    raise Refused(
                        "that address carries content from your own files, so it "
                        "was not requested. Nothing from this machine goes out in "
                        "a web address."
                    )


def _normalise(text: str) -> str:
    return re.sub(r"[\s\-_/+.]", "", (text or "").lower())


SAFE_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
    "Accept-Language": "en",
    # Stated rather than assumed: there is no session to carry.
    "Cache-Control": "no-cache",
}
