"""Per-run V3 Gemini transport. Keep the standard HLE relay and the judge unchanged."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import parse_qsl, urlencode, urlsplit

from ..config import Profile
from ..egress import LIMIT, inference_paths, RESPONSE_HEADERS
from ..inference_policy import validate_inference

MODEL = "gemini-4-hydrogen"
LEVEL = "MEDIUM"
PROTOCOL = "google-generative-ai"
BUDGET = ("The experiment fixes Gemini thinking at medium for every session. "
          "Use thinking_level=medium on every run_subagent call, including nested calls.")


def policy(profile):
    if profile.public.get("model") != MODEL:
        return None
    if profile.public["protocol"] != PROTOCOL or profile.public.get("thinking") != "medium":
        raise ValueError("Expected the Gemini Hydrogen medium route")
    return {"model": MODEL, "all_sessions": LEVEL,
            "transport_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _canonical(obj, key, alias):
    if key in obj and alias in obj:
        raise ValueError("Ambiguous Gemini fields")
    if alias in obj:
        obj[key] = obj.pop(alias)
    result = obj.setdefault(key, {})
    if not isinstance(result, dict):
        raise ValueError("Malformed Gemini configuration")
    return result


def enforce(body):
    if not isinstance(body, dict):
        raise ValueError("Expected a Gemini request")
    validate_inference(PROTOCOL, body)
    gen = _canonical(body, "generationConfig", "generation_config")
    thinking = _canonical(gen, "thinkingConfig", "thinking_config")
    if thinking.keys() - {"thinkingLevel", "thinking_level", "thinkingBudget", "thinking_budget",
                          "includeThoughts", "include_thoughts"}:
        raise ValueError("Unknown thinking option")
    requested = str(thinking.get("thinkingLevel", thinking.get("thinking_level", "UNSET"))).upper()
    include = thinking.get("includeThoughts", thinking.get("include_thoughts"))
    if include is not None and type(include) is not bool:
        raise ValueError("Invalid includeThoughts")
    chosen = {"thinkingLevel": LEVEL}
    if include is not None:
        chosen["includeThoughts"] = include
    gen["thinkingConfig"] = chosen
    return requested if requested in {"HIGH", "XHIGH", "LOW", "MEDIUM", "MINIMAL", "UNSET"} else "OTHER"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        service = self.server
        path = urlsplit(self.path)
        if path.path not in service.paths or path.netloc or path.fragment:
            return self.send_error(403)
        headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
        if self.headers.get("Accept"):
            headers["Accept"] = self.headers["Accept"]
        authenticated = False
        for key, prefix in (("x-goog-api-key", ""), ("Authorization", "Bearer "), ("x-api-key", "")):
            if hmac.compare_digest(self.headers.get(key, "").encode(), (prefix + service.local.key).encode()):
                headers[key] = prefix + service.remote.key
                authenticated = True
        query = []
        for key, value in parse_qsl(path.query, keep_blank_values=True):
            if key == "key" and hmac.compare_digest(value.encode(), service.local.key.encode()):
                query.append((key, service.remote.key))
                authenticated = True
            elif (key, value) == ("alt", "sse"):
                query.append((key, value))
            else:
                return self.send_error(403)
        if not authenticated:
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= LIMIT:
                raise ValueError()
            body = json.loads(self.rfile.read(length))
            requested = enforce(body)
            wire = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
            effective = body["generationConfig"]["thinkingConfig"]["thinkingLevel"]
            if effective != LEVEL:
                raise ValueError()
        except (TypeError, ValueError, RecursionError):
            return self.send_error(400)
        origin = service.origin
        cls = http.client.HTTPSConnection if origin.scheme == "https" else http.client.HTTPConnection
        conn = cls(origin.hostname, origin.port, timeout=service.deadline)
        sent = False
        try:
            service.record(requested, effective)
            conn.request("POST", path.path + ("?" + urlencode(query) if query else ""), body=wire, headers=headers)
            response = conn.getresponse()
            self.send_response(response.status)
            for name, value in response.getheaders():
                if name.lower() in RESPONSE_HEADERS:
                    self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            sent = True
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException):
            if not sent:
                self.send_error(502)
        finally:
            conn.close()


@contextmanager
def transport(profile, timeout, ledger):
    """Only bind to loopback. The Docker-facing relay receives a short-lived credential."""
    if not policy(profile):
        yield profile
        return
    ledger.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def record(requested, effective):
        row = {"time": time.time(), "model": MODEL, "requested": requested, "outbound": effective}
        with lock, ledger.open("a", encoding="ascii") as stream:
            stream.write(json.dumps(row) + "\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        server.paths = inference_paths(profile.public)
        server.origin = urlsplit(profile.public["base_url"])
        server.deadline = timeout
        server.remote, server.record = profile, record
        local = f"http://127.0.0.1:{server.server_port}{server.origin.path.rstrip('/')}"
        # The outer V3 transport logs the original level and pins it at the final hop.
        public = {**profile.public, "base_url": local}
        public.pop("pin_thinking", None)
        server.local = Profile(public, secrets.token_urlsafe(32))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield server.local
        finally:
            server.shutdown()
            thread.join()


def audit_levels(path, expected=None):
    levels = Counter()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("outbound") != LEVEL or row.get("model") != MODEL:
                raise ValueError("Non-medium Gemini request")
            levels[row["requested"]] += 1
    count = sum(levels.values())
    if not count or (expected is not None and count != expected):
        raise ValueError(f"Gemini transport coverage {count}, expected {expected}")
    return {"outbound": LEVEL, "count": count, "requested": dict(levels),
            "overrides": count - levels[LEVEL]}
