"""Loopback services in one networkless Harbor trial. No credentials or gold data."""
import json
import socket
import socketserver
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from model_forward import Forward, LOCAL_PORT


def judge(body):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect("/run/hle-model/judge.sock")
        sock.sendall(json.dumps(body).encode() + b"\n")
        with sock.makefile("rb") as stream:
            return json.load(stream)


class Feedback(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/api/judge":
            return self.send_error(404)
        try:
            n = int(self.headers["Content-Length"])
            if not 0 < n <= 1024 * 1024:
                raise ValueError()
            msg = json.loads(self.rfile.read(n))
            reply = judge({"task_id": msg["task_id"], "answer": msg["answer"]})
        except (ValueError, TypeError, KeyError, OSError):
            return self.send_error(400)
        data = json.dumps(reply).encode()
        self.send_response(200 if "score" in reply else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        service = ThreadingHTTPServer(("127.0.0.1", 9014), Feedback)
        threading.Thread(target=service.serve_forever, daemon=True).start()
    with socketserver.ThreadingTCPServer(("127.0.0.1", LOCAL_PORT), Forward) as server:
        server.daemon_threads = True
        server.serve_forever()
