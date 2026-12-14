"""Disk cache for raw API downloads.

Every raw response is stored under data/raw/<source>/<key>.<ext> together with a
small JSON sidecar recording the URL and the download time, so re-runs never hit
the APIs and we can always say when a file was fetched.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

# Monthly updates (Phase 5 tracking): set MACRO_MAX_AGE_DAYS=N to re-download cached files older than N days.
# Unset (the default), a cached file is never re-downloaded.
MAX_AGE_DAYS = os.environ.get("MACRO_MAX_AGE_DAYS")

_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = "macro-research-client/0.1"


def _safe(key: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._@+-]+", "_", key)
    if len(s) > 120:
        s = s[:80] + "_" + hashlib.md5(key.encode()).hexdigest()[:12]
    return s


def cache_path(source: str, key: str, ext: str) -> Path:
    return RAW / source / f"{_safe(key)}.{ext}"


def fetch(
    url: str,
    source: str,
    key: str,
    ext: str = "csv",
    params: dict | None = None,
    headers: dict | None = None,
    refresh: bool = False,
    timeout: int = 180,
    retries: int = 3,
    pause: float = 0.0,
    compress: bool = False,
) -> Path | None:
    """Download url once and cache it. Returns the cached path, or None if the
    server returned no data (404 / NoRecordsFound), which is also cached as a
    sidecar so we don't ask again."""
    path = cache_path(source, key, ext + (".gz" if compress else ""))
    meta = path.with_suffix(path.suffix + ".meta.json")
    if MAX_AGE_DAYS and meta.exists() and time.time() - meta.stat().st_mtime > float(MAX_AGE_DAYS) * 86400:
        refresh = True
    if not refresh and meta.exists():
        m = json.loads(meta.read_text())
        return path if m.get("status") == 200 and path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(retries):
        try:
            r = _SESSION.get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as e:  # network error -> retry
            last = e
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429:  # rate limited: back off, do not cache
            wait = int(r.headers.get("Retry-After", 60))
            print(f"[cache] 429 from {source}; sleeping {wait}s")
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            last = RuntimeError(f"{r.status_code} {r.text[:200]}")
            time.sleep(5 * (attempt + 1))
            continue
        status = r.status_code
        if status not in (200, 204, 404):
            # 400/401/403/413...: a problem with the request, not "no data" -> don't cache
            raise RuntimeError(f"{status} from {r.url}: {r.text[:300]}")
        if status == 200:
            path.write_bytes(gzip.compress(r.content, 6) if compress else r.content)
        meta.write_text(
            json.dumps(
                {
                    "url": r.url,
                    "status": status,
                    "fetched_utc": datetime.now(timezone.utc).isoformat(),
                    "bytes": len(r.content),
                    "note": "" if status == 200 else r.text[:300],
                },
                indent=1,
            )
        )
        if pause:
            time.sleep(pause)
        return path if status == 200 else None
    raise RuntimeError(f"fetch failed for {url}: {last}")
