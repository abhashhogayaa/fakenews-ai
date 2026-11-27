"""Safe article fetcher: http(s) only, blocks private/loopback hosts (SSRF), size-capped, stdlib HTML parsing."""
import ipaddress
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx

MAX_BYTES = 2_000_000


def _check_host(url: str) -> None:
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("Only http(s) URLs are supported")
    try:
        infos = socket.getaddrinfo(u.hostname, None)
    except socket.gaierror as e:
        raise ValueError("Could not resolve host") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("URL points to a non-public address")


class _Extractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "footer", "header", "aside", "form"}

    def __init__(self):
        super().__init__()
        self.title, self.parts, self._skip, self._in_title, self._in_p = "", [], 0, False, False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "p":
            self._in_p = True

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag == "p":
            self._in_p = False

    def handle_data(self, data):
        d = data.strip()
        if not d:
            return
        if self._in_title:
            self.title += d
        elif self._in_p and not self._skip:
            self.parts.append(d)


def fetch_article(url: str) -> tuple[str | None, str]:
    """Return (title, body_text). Follows up to 3 redirects, re-checking each hop."""
    headers = {"User-Agent": "Mozilla/5.0 (academic fake-news-detector)"}
    with httpx.Client(timeout=10, follow_redirects=False, headers=headers) as client:
        for _ in range(4):
            _check_host(url)
            r = client.get(url)
            if r.is_redirect and r.headers.get("location"):
                url = urljoin(url, r.headers["location"])
                continue
            r.raise_for_status()
            break
        else:
            raise ValueError("Too many redirects")
        html = r.content[:MAX_BYTES].decode(r.encoding or "utf-8", errors="ignore")
    ex = _Extractor()
    ex.feed(html)
    text = " ".join(ex.parts)
    if len(text.split()) < 20:
        raise ValueError("Could not extract enough article text from this page (it may be JS-rendered or paywalled)")
    return (ex.title or None), text
