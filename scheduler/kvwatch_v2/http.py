"""Serve the last published snapshot without touching live engine state."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread


def listen(host, port, read):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/kv-cache":
                self.send_error(404)
                return
            snapshot = read()
            body = json.dumps(snapshot, separators=(",", ":")).encode()
            self.send_response(503 if "error" in snapshot else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    Thread(target=server.serve_forever, name="kvwatch-http", daemon=True).start()
