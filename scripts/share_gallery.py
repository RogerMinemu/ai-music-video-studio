"""Serve GALLERY.html + generated media ONLY (allowlist), with HTTP Basic auth and Range support
(mobile browsers need byte ranges to play/seek MP4). Meant to sit behind a Cloudflare quick tunnel:

    python scripts/share_gallery.py --port 8765 --user studio --password <secret>
    cloudflared tunnel --url http://127.0.0.1:8765

Never exposes configs, logs, source, models or caches.
"""

from __future__ import annotations

import argparse
import base64
import hmac
import mimetypes
import os
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
MEDIA = {".mp4", ".mov", ".webm", ".png", ".jpg", ".jpeg"}
ALLOWED = re.compile(r"^(benchmarks/runs/|projects/[^/]+/(keyframes|renders|previews|output)/)")


class Handler(SimpleHTTPRequestHandler):
    auth_token = ""  # empty = no auth (--no-auth, explicit opt-in)

    def log_message(self, fmt, *args):  # quiet
        pass

    def _authorized(self) -> bool:
        if not self.auth_token:
            return True
        header = self.headers.get("Authorization", "")
        return header.startswith("Basic ") and hmac.compare_digest(header[6:], self.auth_token)

    def _resolve(self) -> Path | None:
        rel = unquote(urlparse(self.path).path).lstrip("/") or "GALLERY.html"
        if rel == "GALLERY.html":
            return ROOT / rel
        if ".." in rel.split("/") or Path(rel).suffix.lower() not in MEDIA or not ALLOWED.match(rel):
            return None
        p = (ROOT / rel).resolve()
        return p if str(p).startswith(str(ROOT)) and p.is_file() else None

    def do_HEAD(self):
        self.do_GET(head=True)

    def do_GET(self, head: bool = False):
        if not self._authorized():
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="AI Music Studio"')
            self.end_headers()
            return
        path = self._resolve()
        if path is None:
            self.send_error(404)
            return
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:  # suffix range: last N bytes
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "private, max-age=300")
        self.end_headers()
        if head:
            return
        with path.open("rb") as fh:
            fh.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = fh.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                pass  # client seeked / closed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--user", default="studio")
    ap.add_argument("--password", default=os.environ.get("STUDIO_SHARE_PASSWORD", ""))
    ap.add_argument("--no-auth", action="store_true",
                    help="serve WITHOUT login: anyone with the tunnel URL sees the allowlisted media")
    a = ap.parse_args()
    if a.no_auth:
        print("WARNING: no auth - the allowlisted media is visible to anyone with the URL", flush=True)
    elif not a.password:
        raise SystemExit("--password (or STUDIO_SHARE_PASSWORD) is required (or --no-auth)")
    else:
        Handler.auth_token = base64.b64encode(f"{a.user}:{a.password}".encode()).decode()
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
