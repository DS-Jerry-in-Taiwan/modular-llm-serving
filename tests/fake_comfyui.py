"""Scriptable fake ComfyUI HTTP server for engine-adapter tests (no GPU, stdlib only).

Implements ``GET /system_stats``, ``POST /prompt``, ``GET /history/<id>``,
``GET /view``, ``POST /interrupt`` and ``POST /upload/image`` (multipart, like
ComfyUI: field ``image`` is the file, ``type``/``subfolder``/``overwrite`` are
form fields; every upload is recorded in ``FakeComfyUI.uploads`` and kept in
``FakeComfyUI.inputs`` by name).  ``upload_status`` makes uploads fail.  Behaviour is scripted per prompt via
``FakeComfyUI.behaviours`` (a list consumed in submit order; the last entry
repeats): ``"complete"``, ``"oom"``, ``"error"`` or ``"hang"`` (runs until
``/interrupt``).  ``ready_after`` makes ``/system_stats`` answer 503 that many
times first (``None`` = never ready).

In-process use: ``fake.launcher`` is a ``ComfyUIEngine`` launcher that starts
serving on the engine's port and returns a process-like handle.  Script use:
``python fake_comfyui.py --listen 127.0.0.1 --port N ...`` serves until
terminated and writes its argv to ``argv.json`` in the working directory, so it
can stand in for ComfyUI's ``main.py``.
"""
from __future__ import annotations

from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import sys
import threading
import urllib.parse
import uuid

OOM_MESSAGE = "CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 11.76 GiB"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def parse_multipart(content_type: str, body: bytes) -> dict[str, dict]:
    """``{field: {"filename", "content_type", "data"}}`` of a ``multipart/form-data`` body."""
    message = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
    fields = {}
    for part in message.iter_parts():
        fields[part.get_param("name", header="content-disposition")] = {
            "filename": part.get_filename(), "content_type": part.get_content_type(),
            "data": part.get_payload(decode=True)}
    return fields


def save_node(graph: dict) -> str:
    """ID of the graph's SaveVideo node (where the fake reports its output)."""
    return next((key for key, node in graph.items() if node.get("class_type") == "SaveVideo"), "15")


def video_bytes(prompt_id: str) -> bytes:
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + prompt_id.encode()


class FakeComfyUI:
    def __init__(self, *, behaviours=("complete",), ready_after: int | None = 0, polls_to_finish: int = 1,
                 port: int | None = None, upload_status: int = 200):
        self.behaviours = list(behaviours)
        self.ready_after = ready_after
        self.polls_to_finish = polls_to_finish
        self.port = port or free_port()
        self.lock = threading.Lock()
        self.prompts: list[dict] = []       # POST /prompt bodies, in order
        self.interrupts = 0
        self.stats_calls = 0
        self.views: list[dict] = []
        self.upload_status = upload_status
        #: POST /upload/image calls, in order: {"name", "type", "subfolder", "overwrite", "content_type", "data"}.
        self.uploads: list[dict] = []
        self.inputs: dict[str, bytes] = {}  # ComfyUI's input folder: name -> bytes
        self.launches: list[list[str]] = []
        self.jobs: dict[str, dict] = {}     # prompt_id -> {"behaviour", "polls", "interrupted"}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.first_poll = threading.Event()

    # -- lifecycle -----------------------------------------------------------

    def serve(self) -> None:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_GET(self):
                fake.handle(self, "GET")

            def do_POST(self):
                fake.handle(self, "POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02},
                                        daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()

    @property
    def running(self) -> bool:
        return self._server is not None

    def launcher(self, argv, *, cwd, log_path):
        self.launches.append(list(argv))
        self.serve()
        return FakeProcess(self)

    # -- HTTP ----------------------------------------------------------------

    def handle(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        url = urllib.parse.urlsplit(handler.path)
        length = int(handler.headers.get("Content-Length") or 0)
        body = handler.rfile.read(length) if length else b""
        if method == "GET" and url.path == "/system_stats":
            with self.lock:
                self.stats_calls += 1
                ready = self.ready_after is not None and self.stats_calls > self.ready_after
            if not ready:
                return self.reply(handler, 503, {"error": "starting"})
            return self.reply(handler, 200, {"system": {"comfyui_version": "fake"},
                                             "devices": [{"name": "cuda:0", "vram_total": 12 * 2**30,
                                                          "vram_free": 4 * 2**30}]})
        if method == "POST" and url.path == "/prompt":
            data = json.loads(body)
            with self.lock:
                index = len(self.prompts)
                self.prompts.append(data)
                behaviour = self.behaviours[min(index, len(self.behaviours) - 1)]
                prompt_id = str(uuid.uuid4())
                node = save_node(data["prompt"])
                prefix = data["prompt"].get(node, {}).get("inputs", {}).get("filename_prefix", "video/x")
                self.jobs[prompt_id] = {"behaviour": behaviour, "polls": 0, "interrupted": False, "prefix": prefix,
                                        "node": node}
            return self.reply(handler, 200, {"prompt_id": prompt_id, "number": index, "node_errors": {}})
        if method == "POST" and url.path == "/upload/image":
            fields = parse_multipart(handler.headers.get("Content-Type", ""), body)
            image = fields.get("image")
            if image is None or not image["filename"]:
                return self.reply(handler, 400, {"error": "no image"})
            text = {k: v["data"].decode() for k, v in fields.items() if k != "image"}
            record = {"name": image["filename"], "type": text.get("type", "input"),
                      "subfolder": text.get("subfolder", ""), "overwrite": text.get("overwrite"),
                      "content_type": image["content_type"], "data": image["data"]}
            with self.lock:
                self.uploads.append(record)
                if self.upload_status != 200:
                    return self.reply(handler, self.upload_status, {"error": "upload refused"})
                self.inputs[record["name"]] = record["data"]
            return self.reply(handler, 200, {"name": record["name"], "subfolder": record["subfolder"],
                                             "type": record["type"]})
        if method == "POST" and url.path == "/interrupt":
            with self.lock:
                self.interrupts += 1
                for job in self.jobs.values():
                    job["interrupted"] = True
            return self.reply(handler, 200, {})
        if method == "GET" and url.path.startswith("/history/"):
            prompt_id = urllib.parse.unquote(url.path[len("/history/"):])
            self.first_poll.set()
            with self.lock:
                job = self.jobs.get(prompt_id)
                if job is None:
                    return self.reply(handler, 200, {})
                job["polls"] += 1
                entry = self.history_entry(prompt_id, job)
            return self.reply(handler, 200, {prompt_id: entry} if entry is not None else {})
        if method == "GET" and url.path == "/view":
            query = dict(urllib.parse.parse_qsl(url.query, keep_blank_values=True))
            self.views.append(query)
            prompt_id = query.get("filename", "").split("_")[0]
            if prompt_id not in self.jobs:
                return self.reply(handler, 404, {"error": "not found"})
            data = video_bytes(prompt_id)
            handler.send_response(200)
            handler.send_header("Content-Type", "video/mp4")
            handler.send_header("Content-Length", str(len(data)))
            handler.end_headers()
            handler.wfile.write(data)
            return None
        return self.reply(handler, 404, {"error": "unknown route"})

    def history_entry(self, prompt_id: str, job: dict):
        behaviour = job["behaviour"]
        if job["interrupted"]:
            return {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": [
                ["execution_interrupted", {"prompt_id": prompt_id, "node_id": "11"}]]}}
        if behaviour == "hang" or job["polls"] < self.polls_to_finish:
            return None  # still running: not in history yet
        if behaviour in ("oom", "error"):
            detail = {"prompt_id": prompt_id, "node_id": "11", "node_type": "SamplerCustomAdvanced",
                      "traceback": ["Traceback (most recent call last):\n", '  File "/secret/path/x.py"\n']}
            if behaviour == "oom":
                detail.update(exception_type="torch.OutOfMemoryError", exception_message=OOM_MESSAGE)
            else:
                detail.update(exception_type="RuntimeError", exception_message="mat1 and mat2 shapes cannot be "
                              "multiplied at /secret/path/model.py")
            return {"outputs": {}, "status": {"status_str": "error", "completed": False,
                                              "messages": [["execution_start", {}], ["execution_error", detail]]}}
        subfolder, _, _ = job["prefix"].rpartition("/")
        return {"outputs": {job["node"]: {"images": [{"filename": f"{prompt_id}_00001_.mp4", "subfolder": subfolder,
                                               "type": "output"}], "animated": [True]}},
                "status": {"status_str": "success", "completed": True, "messages": []}}

    @staticmethod
    def reply(handler: BaseHTTPRequestHandler, status: int, payload) -> None:
        data = json.dumps(payload).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)


class FakeProcess:
    """Process-like handle for an in-process fake server."""

    pid = None

    def __init__(self, fake: FakeComfyUI, exit_code: int | None = None):
        self.fake = fake
        self.exit_code = exit_code
        self.terminated = self.killed = False

    def poll(self):
        if self.exit_code is not None:
            return self.exit_code
        return None if self.fake.running else -15

    def terminate(self):
        self.terminated = True
        self.fake.shutdown()

    def kill(self):
        self.killed = True
        self.fake.shutdown()

    def wait(self, timeout=None):
        return self.poll()


def main(argv: list[str]) -> None:
    port = int(argv[argv.index("--port") + 1])
    with open("argv.json", "w") as handle:
        json.dump(argv, handle)
    fake = FakeComfyUI(port=port)
    fake.serve()
    threading.Event().wait()


if __name__ == "__main__":
    main(sys.argv[1:])
