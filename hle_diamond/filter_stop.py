"""Stop only local reconnects after a terminal Responses API content filter.

Pass the original SSE stream through unchanged. No request or response logging.
An ordinary 4xx or a nonterminal text delta never triggers this guard.
"""

import json

from . import egress


def filtered(line):
    if not line.startswith(b"data:"):
        return False
    try:
        event = json.loads(line[5:])
        if not isinstance(event, dict) or event.get("type") != "response.incomplete":
            return False
        response = event["response"]
        return (
            response.get("status") == "incomplete"
            and response["incomplete_details"].get("reason") == "content_filter"
        )
    except (ValueError, KeyError, AttributeError, TypeError, RecursionError):
        return False


class Monitor:
    def __init__(self, dest, relay):
        self.dest = dest
        self.relay = relay
        self.buf = b""

    def write(self, data):
        lines = (self.buf + data).split(b"\n")
        self.buf = lines.pop()[-262144:]
        if any(filtered(line) for line in lines):
            self.relay.terminal_filter = True
        return self.dest.write(data)

    def __getattr__(self, name):
        return getattr(self.dest, name)


class StopReconnect(egress._Handler):
    def do_POST(self):
        relay = self.server.relay
        if relay.upstream.public.get("protocol") != "openai-responses":
            return super().do_POST()
        if getattr(relay, "terminal_filter", False):
            # This socket exists for exactly one Target attempt. A new task
            # receives a fresh relay. Never resubmit a filtered turn.
            return self.deny(403, "Terminal content_filter already received")
        stream = self.wfile
        self.wfile = Monitor(stream, relay)
        try:
            return super().do_POST()
        finally:
            self.wfile = stream


def install():
    """Apply inside a Codex CLI experiment process without changing shared gateways."""
    if egress._Handler is not StopReconnect:
        egress._Handler = StopReconnect
