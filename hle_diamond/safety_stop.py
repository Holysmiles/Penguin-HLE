"""Opt-in terminal safety-stop sentinel for unattended experiment queues."""

import datetime
import json
import os
from pathlib import Path
import tempfile

from .refusal import kind

SAFETY = {
    "refusal",
    "content_filter",
    "SAFETY",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "MODEL_ARMOR",
}


def wire_reason(calls):
    return next((v for c in calls for v in (c.get("block"), c.get("finish")) if v in SAFETY), None)


def case_reason(row):
    if not row:
        return None
    why = wire_reason((row.get("egress") or {}).get("requests", [])) or kind(row)
    if not why and row.get("status") == "execution_error" and not row.get("answer"):
        if "Google prompt blocked: SAFETY" in (row.get("error") or ""):
            return "SAFETY"
    return why


def path():
    explicit = os.getenv("HLE_SAFETY_STOP_FILE")
    if explicit:
        return Path(explicit)
    root = os.getenv("R")
    if not root:
        return None
    return Path(root) / "user-stop"


def stopped():
    sentinel = path()
    return bool(sentinel and sentinel.is_file())


def trigger(why, **fields):
    sentinel = path()
    if not why or sentinel is None or sentinel.is_file():
        return
    record = dict(
        reason=why,
        stopped_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        auto_resume=False,
        **fields,
    )
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=sentinel.parent, delete=False, encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
        f.write("\n")
    try:
        os.link(f.name, sentinel)
    except FileExistsError:
        pass
    finally:
        Path(f.name).unlink(missing_ok=True)


def check_case(row, fields):
    why = case_reason(row)
    if why:
        trigger(why, source="case", model=row.get("model"), submitted=bool(row.get("answer")), **fields)
        return True
    return False


def enable():
    """Close the local inference path once a terminal block has been reported."""
    from . import egress

    if getattr(egress, "halt_enabled", False):
        return
    egress.halt_enabled = True
    record = egress.record_signal

    def observe(line, entry):
        record(line, entry)
        why = wire_reason([entry])
        if why:
            trigger(
                why,
                source="upstream",
                model=entry.get("model"),
                stage=os.getenv("EXP7_STAGE"),
                target=os.getenv("EXP7_TARGET"),
                http_status=entry.get("status"),
                thinking=entry.get("thinking_level"),
            )

    egress.record_signal = observe
    original = egress._Handler.do_POST

    def guarded(self):
        if stopped():
            return self.deny(503, "Batch halted")
        return original(self)

    egress._Handler.do_POST = guarded
