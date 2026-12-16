"""Valida o download e a retomada com um servidor HTTP local."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio_download import fetch, monitor

payload = b"abcdef0123456789" * 200000


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        start = 0
        if self.path == "/fail":
            self.send_error(403)
            return
        if self.headers.get("Range") and self.path != "/whole":
            start = int(self.headers["Range"][6:-1])
        self.server.offsets.append(start)
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
        self.send_header("Content-Length", str(len(payload)-start))
        self.end_headers()
        try:
            self.wfile.write(payload[start:])
        except OSError:
            pass

    def log_message(self, *args):
        pass


class Downloads(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.file = Path(root.name) / "test.data"
        self.part = self.file.with_name("test.data.part")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.offsets = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = "http://127.0.0.1:" + str(self.server.server_port)

    def test_resume(self):
        self.part.write_bytes(payload[:1337])
        events = []
        with monitor(threading.Event(), lambda m, f: events.append(f)):
            fetch(self.url, self.file, "teste", len(payload), hashlib.sha256(payload).hexdigest())
        self.assertIn(1, events)
        self.assertEqual(self.server.offsets, [1337])
        self.assertEqual(self.file.read_bytes(), payload)
        self.assertFalse(self.part.exists())

    def test_server_ignores_range(self):
        self.part.write_bytes(payload[:1337])
        fetch(self.url + "/whole", self.file, "teste", len(payload))
        self.assertEqual(self.file.read_bytes(), payload)

    def test_forbidden(self):
        with self.assertRaisesRegex(ValueError, "403"):
            fetch(self.url + "/fail", self.file, "teste")
        self.assertFalse(self.file.exists())

    def test_cancellation(self):
        stop = threading.Event()
        stop.set()
        with monitor(stop, print), self.assertRaises(InterruptedError):
            fetch(self.url, self.file, "teste")
        self.assertEqual(self.server.offsets, [])


if __name__ == "__main__":
    unittest.main()
