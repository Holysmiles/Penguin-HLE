"""A credential-scoped inference relay for Docker workloads with networking disabled."""

import base64
import gzip
import hashlib
import hmac
import json
import os
import re
import secrets
import socketserver
import ssl
import threading
import time
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from http.server import BaseHTTPRequestHandler
from io import BytesIO
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

from .config import Profile
from .inference_policy import validate_inference
from .image_receipts import image_receipt
from .model_forward import LOCAL_PORT, SOCKET_PATH

LIMIT = 64 * 1024 * 1024
# Only protocol metadata required by the native clients can leave the container.
REQUEST_HEADERS = {"accept", "content-type", "anthropic-version", "anthropic-beta", "openai-beta"}
RESPONSE_HEADERS = {"content-type", "retry-after", "x-request-id", "request-id"}


def forwarder_path():
    return Path(__file__).with_name("model_forward.py")


def _connect_gpt(conn, transport_budget):
    """Only retry connection setup. The caller sends the HTTP request once."""
    started = time.monotonic()
    path = os.environ.get("HLE_CONNECT_LOG")

    def note(attempt, state):
        if path:
            try:
                with open(path, "a", encoding="utf-8") as log:
                    log.write(
                        json.dumps(
                            dict(
                                at=time.time(),
                                attempt=attempt,
                                state=state,
                                seconds=round(time.monotonic() - started, 3),
                            )
                        )
                        + "\n"
                    )
            except OSError:
                pass

    for attempt in range(1, 5):
        remaining = transport_budget - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Connection budget exhausted")
        conn.timeout = min(12, remaining)
        try:
            conn.connect()
        except ssl.SSLCertVerificationError:
            conn.close()
            note(attempt, "certificate_error")
            raise
        except (TimeoutError, ConnectionError, OSError) as exc:
            conn.close()
            note(attempt, type(exc).__name__)
            if attempt == 4:
                raise
            time.sleep(0.25 * attempt)
        else:
            conn.timeout = transport_budget
            conn.sock.settimeout(transport_budget)
            note(attempt, "connected")
            return


def policy_digest():
    digest = hashlib.sha256()
    for name in ("runtime.py", "egress.py", "inference_policy.py", "image_receipts.py", "model_forward.py"):
        digest.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def inference_paths(profile):
    base = urlsplit(profile["base_url"]).path.rstrip("/")
    protocol = profile["protocol"]
    if protocol == "anthropic-messages":
        return {base.removesuffix("/v1") + "/v1/messages"}
    if protocol == "google-generative-ai":
        version = base if re.search(r"/v\d+(?:alpha|beta)?$", base) else base + "/v1beta"
        stem = version + "/models/" + quote(profile["model"], safe="") + ":"
        return {stem + method for method in ("generateContent", "streamGenerateContent")}
    suffix = {"openai-completions": "/chat/completions", "openai-responses": "/responses"}[protocol]
    return {base + suffix}


def input_images(body, expected):
    """Record inline image evidence without retaining the submitted message or image bytes."""
    result = []

    def collect(raw, mime):
        result.append(image_receipt(base64.b64decode(raw, validate=True), mime, expected))

    def visit(node):
        if isinstance(node, list):
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            mime = node.get("mimeType") or node.get("mime_type") or node.get("media_type")
            if isinstance(mime, str) and mime.startswith("image/") and isinstance(node.get("data"), str):
                collect(node["data"], mime)
            for value in node.values():
                visit(value)
        elif isinstance(node, str) and node.startswith("data:image/") and ";base64," in node[:128]:
            mime, raw = node[5:].split(";base64,", 1)
            collect(raw, mime)

    for field in ("input", "messages", "contents"):
        turns = body.get(field)
        if isinstance(turns, list):
            for turn in turns:
                if isinstance(turn, dict) and turn.get("role") == "user":
                    visit(turn.get("content", turn.get("parts")))
    return result


def _pin_thinking(profile, body):
    """Apply the selected experiment profile to every call, including child sessions."""
    if not profile.get("pin_thinking"):
        return None
    level = profile["thinking"]
    if profile["protocol"] == "openai-responses":
        reasoning = body.get("reasoning")
        if reasoning is None:
            reasoning = body["reasoning"] = {}
        if not isinstance(reasoning, dict):
            raise ValueError("Malformed reasoning")
        reasoning["effort"] = level
        return level
    if profile["protocol"] != "google-generative-ai":
        raise ValueError("Unsupported fixed thinking protocol")

    def field(obj, name, alias):
        if name in obj and alias in obj:
            raise ValueError("Ambiguous Gemini fields")
        if alias in obj:
            obj[name] = obj.pop(alias)
        cfg = obj.setdefault(name, {})
        if not isinstance(cfg, dict):
            raise ValueError("Malformed Gemini configuration")
        return cfg

    gen = field(body, "generationConfig", "generation_config")
    thinking = field(gen, "thinkingConfig", "thinking_config")
    allowed = {
        "thinkingLevel",
        "thinking_level",
        "thinkingBudget",
        "thinking_budget",
        "includeThoughts",
        "include_thoughts",
    }
    if thinking.keys() - allowed:
        raise ValueError("Unknown Gemini thinking field")
    include = thinking.get("includeThoughts", thinking.get("include_thoughts"))
    if include is not None and type(include) is not bool:
        raise ValueError("Invalid includeThoughts")
    result = gen["thinkingConfig"] = {"thinkingLevel": level.upper()}
    if include is not None:
        result["includeThoughts"] = include
    return level.upper()


def record_signal(line, entry):
    """Capture only structured termination metadata from the upstream SSE stream."""
    if not line.startswith(b"data:"):
        return
    try:
        data = json.loads(line[5:])
        if not isinstance(data, dict):
            return
        kind = data.get("type")
        response = data.get("response") or {}
        if kind == "response.incomplete" and (response.get("incomplete_details") or {}).get("reason") == "content_filter":
            entry["block"] = "content_filter"
        if kind == "response.refusal.done" or (
            kind == "response.completed"
            and any(
                part.get("type") == "refusal"
                for obj in response.get("output", [])
                if isinstance(obj, dict)
                for part in obj.get("content", [])
                if isinstance(part, dict)
            )
        ):
            entry["block"] = "refusal"
        block = (data.get("promptFeedback") or {}).get("blockReason")
        candidate = (data.get("candidates") or [{}])[0]
        for name, value in (("block", block), ("finish", candidate.get("finishReason"))):
            if isinstance(value, str) and re.fullmatch(r"[A-Z_]{1,50}", value):
                entry[name] = value
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, RecursionError):
        pass


class ModelRelay:
    """Keep the upstream key and selected route on the host, exposing only local inference."""

    def __init__(self, directory, upstream, timeout, expected=()):
        self.socket_path = Path(directory) / Path(SOCKET_PATH).name
        self.upstream = upstream
        self.timeout = timeout
        self.expected = tuple(expected)
        self.receipts = []
        self.denied = Counter()
        self.origin = urlsplit(upstream.public["base_url"])
        self.paths = inference_paths(upstream.public)
        local = f"http://127.0.0.1:{LOCAL_PORT}{self.origin.path.rstrip('/')}"
        self.google_xhigh = (upstream.public["protocol"] == "google-generative-ai"
                             and upstream.public["model"] == "gemini-4-hydrogen"
                             and upstream.public.get("thinking") == "xhigh")
        public = {**upstream.public, "base_url": local}
        if self.google_xhigh:
            public["google_xhigh_via_relay"] = True
        self.profile = Profile(public, secrets.token_urlsafe(32))

    def __enter__(self):
        class Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True

        # Unix-domain client addresses do not have HTTP-style (address, port) pairs.
        self.server = Server(os.fspath(self.socket_path), _Handler)
        self.socket_path.chmod(0o600)
        self.server.relay = self
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                                       daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.socket_path.unlink(missing_ok=True)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(self.server.relay.timeout)

    def deny(self, code, reason):
        self.server.relay.denied[reason] += 1
        self.send_error(code, reason)

    def do_GET(self):
        self.deny(403, "Only inference POST requests are available")

    def do_POST(self):
        relay = self.server.relay
        dest = urlsplit(self.path)
        if dest.netloc or dest.fragment or dest.path not in relay.paths:
            self.deny(403, "Only the selected inference endpoint is available")
            return
        forwarded = {name: value for name, value in self.headers.items() if name.lower() in REQUEST_HEADERS}
        authenticated = False
        for header, prefix in (("Authorization", "Bearer "), ("x-api-key", ""), ("x-goog-api-key", "")):
            if hmac.compare_digest(self.headers.get(header, "").encode(), (prefix + relay.profile.key).encode()):
                forwarded[header] = prefix + relay.upstream.key
                authenticated = True
        query = []
        for key, value in parse_qsl(dest.query, keep_blank_values=True):
            if key == "key" and hmac.compare_digest(value.encode(), relay.profile.key.encode()):
                query.append((key, relay.upstream.key))
                authenticated = True
            elif (key, value) in {("alt", "sse"), ("beta", "true")}:
                query.append((key, value))
            else:
                self.deny(403, "Unsupported inference query")
                return
        if not authenticated:
            self.deny(403, "Inference credential required")
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= LIMIT:
                self.deny(413, "Inference request exceeds size limit")
                return
            wire = self.rfile.read(size)
            encoding = self.headers.get("Content-Encoding", "identity").lower()
            if encoding == "gzip":
                with gzip.GzipFile(fileobj=BytesIO(wire)) as zipped:
                    wire = zipped.read(LIMIT + 1)
            elif encoding != "identity":
                self.deny(415, "Unsupported content encoding")
                return
            if len(wire) > LIMIT:
                self.deny(413, "Inference request exceeds size limit")
                return
            body = json.loads(wire)
            protocol = relay.upstream.public["protocol"]
            if not isinstance(body, dict) or (protocol != "google-generative-ai"
                                               and body.get("model") != relay.upstream.public["model"]):
                self.deny(403, "Only the selected model is available")
                return
            try:
                validate_inference(protocol, body)
            except ValueError as exc:
                # The validator returns fixed protocol diagnostics only.
                self.deny(400, str(exc))
                return
            if relay.google_xhigh:
                generation = body.get("generationConfig")
                thinking = generation.get("thinkingConfig") if isinstance(generation, dict) else None
                if (not isinstance(thinking, dict) or thinking.get("thinkingLevel") not in ("HIGH", "XHIGH")
                        or thinking.keys() - {"thinkingLevel", "includeThoughts"}
                        or "thinking_config" in generation or "generation_config" in body):
                    self.deny(400, "Expected a Gemini level-based thinking request")
                    return
                # Penguin's bundled Google SDK sends HIGH for xhigh.
                thinking["thinkingLevel"] = "XHIGH"
            effort = _pin_thinking(relay.upstream.public, body)
            images = input_images(body, relay.expected)
            # Send the exact object checked above even when a client used duplicate JSON keys.
            wire = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
        except (ValueError, OSError, EOFError, RecursionError, RuntimeError):
            self.deny(400, "Invalid inference JSON or media")
            return

        # Append before connecting so concurrent native calls retain request order.
        entry = {"path": dest.path, "model": relay.upstream.public["model"], "images": images, "status": None}
        if relay.google_xhigh:
            entry["thinking_level"] = "XHIGH"
        if effort is not None:
            entry["thinking_level"] = effort
        started = time.monotonic()
        relay.receipts.append(entry)
        cls = HTTPSConnection if relay.origin.scheme == "https" else HTTPConnection
        conn = cls(relay.origin.hostname, relay.origin.port, timeout=relay.timeout)
        try:
            forwarded["Accept-Encoding"] = "identity"
            if cls is HTTPSConnection and relay.upstream.public["model"] == "gpt-6.2-sol":
                _connect_gpt(conn, relay.timeout)
            conn.request("POST", dest.path + ("?" + urlencode(query) if query else ""),
                         body=wire, headers=forwarded)
            response = conn.getresponse()
            entry["status"] = response.status
            if not 200 <= response.status < 300:
                # Do not send redirects or upstream exception bodies (which can echo secrets) to a solver.
                try:
                    details = json.loads(response.read(65536)).get("error", {})
                    if isinstance(details, dict):
                        entry["error_type"] = next((v for k in ("code", "type", "status")
                            if isinstance(v := details.get(k), str) and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]{0,64}", v)), None)
                except (ValueError, AttributeError):
                    pass
                self.send_error(response.status if response.status >= 400 else 502, "Upstream inference failed")
                return
            self.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() in RESPONSE_HEADERS:
                    self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            observe = protocol in ("openai-responses", "google-generative-ai") and "text/event-stream" in response.getheader("content-type", "")
            pending = b""
            while chunk := response.read1(64 * 1024):
                if observe:
                    lines = (pending + chunk).split(b"\n")
                    pending = lines.pop()[-262144:]
                    for line in lines:
                        record_signal(line, entry)
                self.wfile.write(chunk)
                self.wfile.flush()
            if pending:
                record_signal(pending, entry)
        except (OSError, HTTPException) as exc:
            entry["transport_error"] = type(exc).__name__
            if entry["status"] is None:
                self.send_error(502, "Inference transport failed")
        finally:
            entry["seconds"] = round(time.monotonic() - started, 4)
            conn.close()
