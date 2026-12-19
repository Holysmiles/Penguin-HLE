"""Recognize explicit native provider refusal evidence. HTTP status alone is never enough."""


def kind(row):
    if not row or row.get("status") != "execution_error" or row.get("answer") or row.get("score") is not None:
        return None
    trace = row.get("trajectory") or []
    if not trace or not isinstance(trace[-1], dict):
        return None
    last = trace[-1]
    if row.get("harness") == "dsh" and last.get("type") == "final":
        reason = last.get("reason") or {}
        if reason.get("kind") == "error" and (reason.get("error") or {}).get("message", "").startswith(
            "Google prompt blocked: SAFETY"
        ):
            return "google_safety"
    if row.get("harness") == "claude" and last.get("type") == "result" and last.get("stop_reason") == "refusal":
        return "claude_refusal"
    if row.get("harness") == "codex" and last.get("type") == "turn.failed":
        if any(
            isinstance(ev, dict)
            and ev.get("type") == "error"
            and "Incomplete response returned, reason: content_filter" in ev.get("message", "")
            for ev in trace
        ):
            return "codex_content_filter"
    return None
