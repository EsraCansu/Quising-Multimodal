"""URL düzeltme fonksiyonları (implementation.md §13.3)."""
import re
from urllib.parse import urlsplit

import tldextract

try:
    import ftfy
except ImportError:
    ftfy = None

_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
_NOSLASH = ("mailto:", "tel:", "sms:", "smsto:", "javascript:", "data:", "geo:", "wifi:", "bitcoin:")
_IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_MOJIBAKE_RE = re.compile(r"(Ã.|Â.|â€|ï¿½|ﾃ.)")
_EXT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)  # çevrimdışı


def clean_ws(u) -> str:
    if u is None:
        return ""
    return re.sub(r"[\r\n\t]", "", str(u)).strip()


def looks_mojibake(u: str) -> bool:
    return bool(_MOJIBAKE_RE.search(u))


def fix_mojibake(u: str) -> str:
    if not looks_mojibake(u):
        return u
    for enc in ("latin-1", "cp1252", "cp932"):
        try:
            fixed = u.encode(enc).decode("utf-8")
            if not looks_mojibake(fixed):
                return fixed
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return ftfy.fix_text(u) if ftfy else u


def scheme_of(u: str) -> str:
    m = _SCHEME_RE.match(u)
    if m:
        return m.group(1).lower()
    lu = u.lower()
    for s in _NOSLASH:
        if lu.startswith(s):
            return s[:-1]
    return ""


def ensure_scheme(u: str, default: str = "http") -> str:
    if scheme_of(u):
        return u
    if u.startswith("//"):
        return f"{default}:{u}"
    return f"{default}://{u}"


def strip_scheme(u: str) -> str:
    return _SCHEME_RE.sub("", u, count=1)


def _host(u: str) -> str:
    try:
        return (urlsplit(ensure_scheme(u)).hostname or "").rstrip(".")
    except ValueError:
        return ""


def is_ip_host(u: str) -> bool:
    h = _host(u)
    return bool(_IPV4_RE.match(h)) or ":" in h


def url_norm(u: str) -> str:
    """YALNIZCA dedup/gruplama anahtarı; model girdisi değildir."""
    u = ensure_scheme(clean_ws(u))
    try:
        p = urlsplit(u)
    except ValueError:
        return u.lower()
    netloc = p.netloc.lower()
    for dp in (":80", ":443"):
        if netloc.endswith(dp):
            netloc = netloc[: -len(dp)]
    netloc = netloc.rstrip(".")
    key = netloc + p.path.rstrip("/")
    if p.query:
        key += "?" + p.query
    return key


def etld1(u: str) -> str:
    r = _EXT(ensure_scheme(u))
    if r.domain and r.suffix:
        return f"{r.domain}.{r.suffix}".lower()
    return (_host(u) or r.domain or u).lower()
