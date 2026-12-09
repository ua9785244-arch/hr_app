"""Receives Paymob callbacks. Run next to the Streamlit app:  python webhook_server.py

Streamlit cannot receive webhooks, so this tiny server shares the same SQLite file.
Put it behind HTTPS (nginx/Caddy) and set the public URL as PUBLIC_WEBHOOK_URL and in the
Paymob dashboard (Transaction Processed Callback).
"""
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import auth
import payments

MAX_BODY = 256 * 1024
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("webhook")


class Handler(BaseHTTPRequestHandler):
    def _reply(self, status: int, text: str):
        data = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._reply(200, "ok") if self.path == "/health" else self._reply(404, "not found")

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/paymob/webhook":
            return self._reply(404, "not found")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self._reply(413, "bad size")
            payload = json.loads(self.rfile.read(length))
            received = (parse_qs(url.query).get("hmac") or [""])[0]
            status, message = payments.handle_callback(payload, received)
            logger.info("callback -> %s %s", status, message)
            self._reply(status, message)
        except (ValueError, json.JSONDecodeError):
            self._reply(400, "bad request")
        except Exception:
            logger.exception("webhook failed")
            self._reply(500, "error")  # non-2xx makes Paymob retry later

    def log_message(self, *args):  # keep query strings (hmac) out of access logs
        pass


if __name__ == "__main__":
    auth.init_db()
    port = int(os.environ.get("WEBHOOK_PORT", "8085"))
    logger.info("Listening on 127.0.0.1:%s (put HTTPS proxy in front)", port)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
