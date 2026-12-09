"""Local web page for the Group Assistant.

Starts a small web server on this computer only (127.0.0.1) and opens the page in your
browser. The page talks to this server; the server calls Claude through group_assistant.py,
so the API key stays here and is never sent to the browser.

Usage (from the repository folder):
    .venv\\Scripts\\python.exe Capstone\\web_app.py            # opens http://127.0.0.1:8765
    .venv\\Scripts\\python.exe Capstone\\web_app.py --port 9000 --no-browser

Each browser tab gets its own conversation, kept in memory only while the server runs.
The privacy guardrail runs before anything is sent to Claude, exactly as in the chat version.
Requests are never written to disk or to the server log.
"""

import argparse
import json
import re
import secrets
import urllib.parse
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anthropic

from group_assistant import RUN_LOG, GroupAssistant, load_api_key
from library import load_library
from vector_store import LibrarySearch
from worksheets import WORKSHEET_DIR

HERE = Path(__file__).resolve().parent
PAGE = HERE / "static" / "index.html"
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
FILE_NAME_RE = re.compile(r"^[a-z0-9-]+\.docx$")
MAX_REQUEST_CHARS = 4000
MAX_SESSIONS = 50


class Sessions:
    """One GroupAssistant (conversation) per browser tab, in memory only."""

    def __init__(self):
        self.client = anthropic.Anthropic(api_key=load_api_key())
        self.docs = load_library()
        self.library = LibrarySearch()  # one vector database, shared by all conversations
        self.items = {}  # session id -> (assistant, lock)
        self.lock = threading.Lock()

    def new(self):
        with self.lock:
            if len(self.items) >= MAX_SESSIONS:  # drop the oldest conversation
                self.items.pop(next(iter(self.items)))
            sid = secrets.token_urlsafe(16)
            self.items[sid] = (GroupAssistant(client=self.client, docs=self.docs, library=self.library,
                                           run_log=RUN_LOG),
                               threading.Lock())
            return sid

    def get(self, sid):
        with self.lock:
            return self.items.get(sid)

    def drop(self, sid):
        with self.lock:
            self.items.pop(sid, None)


def make_handler(sessions):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GroupAssistant"

        def log_message(self, fmt, *args):  # keep request details out of the console
            pass

        def _send(self, status, body, content_type="application/json; charset=utf-8", headers=None):
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'; img-src 'self' data:")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_REQUEST_CHARS * 4:
                return None
            try:
                return json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return None

        def _same_origin(self):
            # Only this page may call the API (blocks other websites from using it).
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            return origin is None or origin in (f"http://{host}",)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path.startswith("/files/"):
                # Worksheets the assistant created. Only plain .docx names from the worksheet
                # folder are served, so no other file on this computer can be requested.
                name = urllib.parse.unquote(self.path[len("/files/"):])
                path = WORKSHEET_DIR / name
                if not FILE_NAME_RE.match(name) or not path.is_file():
                    return self._send(404, {"error": "Not found"})
                self._send(200, path.read_bytes(), DOCX_TYPE,
                           {"Content-Disposition": f'attachment; filename="{name}"'})
            else:
                self._send(404, {"error": "Not found"})

        def do_POST(self):
            if not self._same_origin():
                return self._send(403, {"error": "Forbidden"})
            body = self._read_json()
            if body is None:
                return self._send(400, {"error": "Bad request"})

            if self.path == "/api/session":
                return self._send(200, {"session": sessions.new()})
            if self.path == "/api/reset":
                sessions.drop(str(body.get("session", "")))
                return self._send(200, {"session": sessions.new()})
            if self.path != "/api/ask":
                return self._send(404, {"error": "Not found"})

            entry = sessions.get(str(body.get("session", "")))
            if entry is None:
                return self._send(409, {"error": "This conversation has expired. Start a new one."})
            text = str(body.get("text", "")).strip()
            if not text:
                return self._send(400, {"error": "Type a request first."})
            if len(text) > MAX_REQUEST_CHARS:
                return self._send(400, {"error": f"Please keep requests under {MAX_REQUEST_CHARS} characters."})

            assistant, lock = entry
            if not lock.acquire(blocking=False):
                return self._send(429, {"error": "Still working on your last request."})
            try:
                result = assistant.ask(text)
                # The page gets a download link for each worksheet, not its location on disk.
                result["files"] = [{"name": f["name"], "title": f["title"], "kind": f["kind"],
                                    "url": "/files/" + urllib.parse.quote(f["name"])}
                                   for f in result.get("files", [])]
                return self._send(200, result)
            except anthropic.AuthenticationError:
                return self._send(500, {"error": "The API key was rejected."})
            except anthropic.RateLimitError:
                return self._send(503, {"error": "Rate limited by the API. Wait a moment and try again."})
            except anthropic.APIStatusError as e:
                return self._send(502, {"error": f"API error {e.status_code}. Please try again."})
            except anthropic.APIConnectionError:
                return self._send(502, {"error": "Couldn't connect to the Anthropic API."})
            except (RuntimeError, json.JSONDecodeError) as e:
                return self._send(500, {"error": str(e)})
            finally:
                lock.release()

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Group Assistant web page (local only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sessions = Sessions()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(sessions))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Group Assistant is running at {url}  (only this computer can open it)")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
