"""Local experiment journal. Keep credentials, text and reference data in private receipts."""

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time


def journal(kind, action, **fields):
    if not os.getenv("EXP7_EVENTS"):
        return
    path = Path(os.environ["EXP7_EVENTS"])
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(
        time=datetime.now().astimezone().isoformat(timespec="seconds"),
        kind=kind,
        action=action,
        **fields,
    )
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


def reason(row):
    from .refusal import kind

    if kind(row):
        return kind(row), False
    requests = row.get("egress", {}).get("requests", [])
    last = requests[-1] if requests else {}
    if last.get("block") or last.get("finish") in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION"):
        return last.get("block") or last["finish"], False
    if (
        row.get("status") == "execution_error"
        and (row.get("metadata") or {}).get("skill_reads", {}).get("status") == "missing"
    ):
        return "skill_read_missing", True
    if row.get("harness") == "dsh" and row.get("status") == "execution_error" and not row.get("answer"):
        final = (row.get("trajectory") or [{}])[-1]
        detail = (final.get("reason") or {}) if isinstance(final, dict) else {}
        err = detail.get("error") or {} if isinstance(detail, dict) else {}
        if isinstance(err, dict) and err.get("message") == "Upstream response stream was interrupted":
            return "stream_interrupted", True
    if row.get("status") == "grading_error":
        return row.get("error_type") or "grading_error", row.get("error_type") != "VerifierTimeoutError"
    if row.get("status") == "execution_error" and not row.get("answer"):
        if last.get("status") in (408, 429, 500, 502, 503, 504) or last.get("transport_error"):
            return last.get("transport_error") or f'HTTP {last["status"]}', True
        if "answer: length." in (row.get("error") or "") or last.get("finish") == "MAX_TOKENS":
            return "output_length", True
    if last.get("status") and last["status"] != 200:
        return f'HTTP {last["status"]}', False
    return row.get("error_type") or row["status"], False


def _relative_receipt(path):
    root = os.getenv("R")
    if root:
        try:
            return str(path.relative_to(root))
        except ValueError:
            pass
    return str(path)


def monitor(evaluate, cfg, env, task, state, expected_state, case, repeat, *, source=None):
    if not os.getenv("EXP7_EVENTS"):
        return evaluate(cfg, env, task, state, expected_state, case, repeat, source=source)
    from .safety_stop import check_case, stopped

    halt = os.getenv("EXP7_HALT") == "1" or os.getenv("HLE_SAFETY_STOP") == "1"
    if halt and stopped():
        raise RuntimeError("Safety refusal, batch stopped")
    fields = dict(
        target=cfg.target,
        stage=os.getenv("EXP7_STAGE"),
        task=task["id"],
        repeat=repeat,
        receipt=_relative_receipt(case),
        state=expected_state,
    )
    cache = case / "result.json"
    prior = json.loads(cache.read_text()) if cache.exists() else None
    if prior and prior["status"] not in ("graded", "completed") and not prior.get("agent_timeout_count"):
        if (prior["id"], prior["repeat"], prior["harness"], prior["model"], prior["state_sha256"]) != (
            task["id"],
            repeat,
            cfg.target,
            cfg.model.public["model"],
            expected_state,
        ):
            raise ValueError("Different cached identity")
        if halt and check_case(prior, fields):
            return prior
        if (
            os.getenv("EXP7_RECOVER") == "1"
            and prior["status"] in ("execution_error", "grading_error")
            and not prior.get("verifier_timeout_count")
        ):
            journal("recover", "断点补齐未判分记录，判分异常使用原提交", **fields)
            row = evaluate(cfg, env, task, state, expected_state, case, repeat, source=source)
            if halt and check_case(row, fields):
                return row
        else:
            row = prior
    else:
        row = evaluate(cfg, env, task, state, expected_state, case, repeat, source=source)
        if halt and check_case(row, fields):
            journal("safety_stop", "已记录安全拦截，停止本批次", **fields)
            return row
    if row["status"] == "graded":
        if not prior or prior["status"] != "graded":
            if row.get("error_type") or row.get("verifier_timeout_count"):
                journal(row.get("error_type") or "verifier_timeout", "按原超时规则判分", **fields)
            elif any(
                r.get("status") != 200 or r.get("transport_error")
                for r in row.get("egress", {}).get("requests", [])
            ):
                journal("native_recovery", "客户端已恢复，保留提交", **fields)
        return row
    kind, retry = reason(row)
    if retry and not (halt and stopped()) and not any((case / "attempts").glob("failed-*/result.json")):
        judge = row["status"] == "grading_error"
        journal(kind, "保留提交，仅重判一次" if judge else "退避后仅补跑本题一次", **fields)
        time.sleep(15 if kind == "HTTP 429" else 5)
        if halt and stopped():
            return row
        row = evaluate(cfg, env, task, state, expected_state, case, repeat, source=source)
        if halt and check_case(row, fields):
            journal("safety_stop", "已记录安全拦截，停止本批次", **fields)
            return row
        if row["status"] == "graded":
            journal(kind, "重判成功" if judge else "补跑成功", **fields)
            return row
        kind, _ = reason(row)
    journal(kind, "保留未判分回执，待复核", **fields)
    return row


def watch_optimizer(stack, relay, diagnostics, workspace):
    """Observe the optimizer's private relay without persisting message bodies."""
    if not os.getenv("EXP7_EVENTS"):
        return
    import threading
    from .runtime import write_json

    rel = _relative_receipt(workspace)
    parts = Path(rel).parts
    fields = dict(
        target=parts[0] if len(parts) >= 1 else os.getenv("EXP7_TARGET"),
        stage=parts[1] if len(parts) >= 2 else os.getenv("EXP7_STAGE"),
        receipt=str(Path(rel).parent),
    )
    stop = threading.Event()
    seen = set()

    def observe():
        previous = None
        while not stop.wait(5):
            calls = [dict(call) for call in relay.receipts]
            if calls == previous:
                continue
            previous = calls
            try:
                write_json(diagnostics / "live-requests.json", calls)
                for i, call in enumerate(calls, 1):
                    status = call.get("status")
                    issue = call.get("transport_error") or call.get("block")
                    if status and status >= 400:
                        issue = f"HTTP {status}"
                    if issue and (i, issue) not in seen:
                        seen.add((i, issue))
                        journal(
                            issue,
                            "记录优化器请求异常，等待客户端恢复和冻结核验",
                            request=i,
                            **fields,
                        )
            except OSError:
                continue

    thread = threading.Thread(target=observe, daemon=True)
    thread.start()
    stack.callback(thread.join, 6)
    stack.callback(stop.set)
