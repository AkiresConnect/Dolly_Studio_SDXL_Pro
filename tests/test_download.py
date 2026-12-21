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

    def test_queue(self):
        from studio_download import DownloadQueue
        q = DownloadQueue()
        gate = threading.Event()
        self.assertTrue(q.enqueue("a", "A", lambda: gate.wait(4)))
        self.assertFalse(q.enqueue("a", "A", lambda: None))
        q.enqueue("b", "B", lambda: "unexpected")
        q.cancel("b")
        q.enqueue("c", "C", lambda: 1/0)
        q.enqueue("d", "D", lambda: "ok")
        gate.set()
        q.pending.join()
        self.assertFalse(q.busy())
        self.assertEqual([item[0] for item in q.snapshot().values()],
                         ["Disponível", "Cancelado", "Falha", "Disponível"])

    def test_repo_parallel_and_cached(self):
        from unittest.mock import patch
        from studio_download import prepare_repo, report, repo_ready
        names = ["model_index.json", "scheduler/scheduler_config.json"]
        for tok in ("tokenizer", "tokenizer_2"):
            names.extend(tok + "/" + n for n in ("merges.txt", "vocab.json", "tokenizer_config.json", "special_tokens_map.json"))
        for mod in ("text_encoder", "text_encoder_2", "unet", "vae"):
            stem = "model" if mod.startswith("text") else "diffusion_pytorch_model"
            names.extend([mod + "/config.json", f"{mod}/{stem}.fp16.safetensors"])
        barrier = threading.Barrier(2, timeout=4)
        events = []
        def download(url, target, *args, **kwargs):
            target.parent.mkdir(exist_ok=True, parents=True)
            if target.suffix == ".safetensors":
                barrier.wait()
                report("weights", .5)
            target.write_bytes(b"x")
        with patch("studio_download.requests.Session.get") as get, patch("studio_download.fetch", side_effect=download) as call:
            get.return_value.json.return_value = dict(sha="rev", siblings=[dict(rfilename=n, size=1) for n in names])
            with monitor(threading.Event(), lambda msg, frac: events.append(frac)):
                path = prepare_repo("test/mock", self.file.parent)
            self.assertTrue(repo_ready(path))
            self.assertEqual(events[-1], 1)
            self.assertEqual(prepare_repo("test/mock", self.file.parent), path)
            self.assertEqual(call.call_count, 18)
            get.assert_called_once()

    def test_check_before_weights(self):
        from unittest.mock import patch
        from studio_download import inspect_repo, prepare_generic_repo
        with patch("studio_download.check_hub_access"), patch("studio_download.fetch") as fetch_mock, patch("studio_download.requests.Session.get") as get:
            get.return_value.json.return_value = dict(sha="rev", siblings=[
                dict(rfilename="transformer/model.safetensors", size=2**60)])
            self.assertIn("insuficiente", inspect_repo("Wan-AI/mock", self.file.parent))
            with self.assertRaisesRegex(ValueError, "Disco insuficiente"):
                prepare_generic_repo("Wan-AI/mock", self.file.parent, "video_hub")
            fetch_mock.assert_not_called()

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
