"""Polite HTTP fetching: robots.txt check, fixed delay between requests, retries."""

from __future__ import annotations

import os
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_USER_AGENT = "lab-matcher-scraper/0.1 (educational research project)"
DEFAULT_DELAY_SECONDS = 1.0
TIMEOUT_SECONDS = 20


class RobotsDisallowed(Exception):
    """Raised when robots.txt does not allow fetching a URL."""


class PoliteFetcher:
    def __init__(
        self,
        user_agent: str | None = None,
        delay_seconds: float | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.user_agent = user_agent or os.getenv("SCRAPER_USER_AGENT", DEFAULT_USER_AGENT)
        if delay_seconds is None:
            delay_seconds = float(os.getenv("SCRAPER_DELAY_SECONDS", DEFAULT_DELAY_SECONDS))
        self.delay_seconds = delay_seconds
        self.session = session or self._make_session()
        self._robots: dict[str, RobotFileParser] = {}
        self._last_request = 0.0

    def _make_session(self) -> requests.Session:
        session = requests.Session()
        session.headers["User-Agent"] = self.user_agent
        retry = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def _wait(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.delay_seconds:
            time.sleep(self.delay_seconds - elapsed)
        self._last_request = time.monotonic()

    def _robots_for(self, url: str) -> RobotFileParser:
        parts = urlparse(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            parser = RobotFileParser()
            self._wait()
            resp = self.session.get(f"{origin}/robots.txt", timeout=TIMEOUT_SECONDS)
            if resp.status_code >= 400:
                parser.parse([])  # no robots.txt: everything allowed
            else:
                parser.parse(resp.text.splitlines())
            self._robots[origin] = parser
        return self._robots[origin]

    def get(self, url: str) -> requests.Response:
        """Fetch a URL after checking robots.txt. Returns the final response (after redirects)."""
        if not self._robots_for(url).can_fetch(self.user_agent, url):
            raise RobotsDisallowed(url)
        self._wait()
        resp = self.session.get(url, timeout=TIMEOUT_SECONDS)
        resp.raise_for_status()
        if "charset" not in resp.headers.get("Content-Type", "").lower():
            # requests falls back to ISO-8859-1 for text/* without a charset; most pages are UTF-8.
            resp.encoding = resp.apparent_encoding or "utf-8"
        return resp
