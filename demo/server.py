"""Forager presentation server: the live API and the built deck, on one port.

    .venv/bin/python demo/server.py            # http://127.0.0.1:8780
    .venv/bin/python demo/server.py --port 9000

Standard library only for the server itself; the live endpoints import the project's own
`ffs` package (numpy, and torch for the GPU benchmark). Binds to localhost.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import engine  # noqa: E402

DIST = HERE / "web" / "dist"
STARTED = time.time()


def _q(qs: dict[str, list[str]], key: str, default: str = "") -> str:
    v = qs.get(key)
    return v[0] if v else default


class Handler(BaseHTTPRequestHandler):
    server_version = "ForagerDemo/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("  %s\n" % (fmt % args))

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json; charset=utf-8")

    def _error(self, code: int, msg: str) -> None:
        self._json({"error": msg}, code)

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        if u.path == "/api/live":
            return self._live(parse_qs(u.query))
        if u.path.startswith("/api/"):
            return self._api("GET", u.path, parse_qs(u.query))
        return self._static(u.path)

    def do_POST(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        if not u.path.startswith("/api/"):
            return self._error(404, "not found")
        return self._api("POST", u.path, parse_qs(u.query))

    def _api(self, method: str, path: str, qs: dict[str, list[str]]) -> None:
        try:
            if path == "/api/health":
                return self._json({"ok": True, "uptime_s": round(time.time() - STARTED)})
            if path == "/api/trace":
                return self._json(engine.trace(_q(qs, "regime", "diminishing"), float(_q(qs, "sigma", "1.2")),
                                               _q(qs, "policy", "guarded"), int(_q(qs, "seed", "0"))))
            if path == "/api/gpu" and method == "POST":
                return self._json(engine.gpu())
            return self._error(404, f"no endpoint {method} {path}")
        except (KeyError, ValueError) as exc:
            return self._error(400, str(exc).strip("'\""))
        except Exception as exc:  # noqa: BLE001 - report, keep serving
            traceback.print_exc()
            return self._error(500, f"{type(exc).__name__}: {exc}")

    def _live(self, qs: dict[str, list[str]]) -> None:
        """Stream a real LLM-agent attack run on the mock range as Server-Sent Events.

        One batched model call per tick; the run is capped (ticks, workers) so a paid API key
        cannot run away. Each `emit` from demo_llm.run_demo is forwarded as one SSE message."""
        from ffs.realism.demo_llm import run_demo
        from ffs.realism.llm_backends import make_backend

        def clamp(name: str, default: int, lo: int, hi: int) -> int:
            try:
                return max(lo, min(hi, int(_q(qs, name, str(default)))))
            except ValueError:
                return default

        kind = _q(qs, "backend", "auto")
        model = _q(qs, "model", "")
        workers = clamp("workers", 4, 1, 8)
        services = clamp("services", 16, workers, 40)
        ticks = clamp("ticks", 120, 10, 120)          # hard cap: bounds API spend
        seed = clamp("seed", 11, 0, 10_000)
        regime = "diminishing" if _q(qs, "regime", "constant") == "diminishing" else "constant"
        try:
            sigma = max(0.0, min(2.0, float(_q(qs, "sigma", "1.0"))))
        except ValueError:
            sigma = 1.0

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj: Any) -> None:
            self.wfile.write(b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n")
            self.wfile.flush()
            if obj["kind"] == "tick":
                time.sleep(0.25)  # memoized steps return at once; keep them slow enough to follow

        try:
            backend = make_backend(kind, model) if model else make_backend(kind)
        except Exception as exc:  # noqa: BLE001 - report to the client, keep serving
            return send({"kind": "error", "message": f"{type(exc).__name__}: {exc}"})
        send({"kind": "meta", "backend": getattr(backend, "device", None) or "scripted",
              "workers": workers, "services": services, "ticks": ticks})
        try:
            run_demo(backend, n_services=services, workers=workers, sigma=sigma, seed=seed,
                     regime=regime, max_ticks=ticks, verbose=False, emit=send)
        except (BrokenPipeError, ConnectionResetError):
            pass  # client navigated away mid-stream
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            try:
                send({"kind": "error", "message": f"{type(exc).__name__}: {exc}"})
            except OSError:
                pass

    def _static(self, path: str) -> None:
        if not DIST.exists():
            return self._send(200, b"<h1>Deck not built</h1><p>Run <code>sh demo/present.sh</code>, "
                                   b"or <code>npm run build</code> in demo/web.</p>", "text/html")
        rel = path.lstrip("/") or "index.html"
        target = (DIST / rel).resolve()
        if not str(target).startswith(str(DIST.resolve())) or not target.is_file():
            target = DIST / "index.html"
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Forager presentation on http://{a.host}:{a.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
