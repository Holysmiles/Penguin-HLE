"""Pi's JSON print mode with explicitly attached images and an isolated model catalog."""

import re

from .common import (
    Invocation, Outcome, TargetRequest, Unsupported, json_lines, materialize_state, redact,
    write_private_json,
)


def endpoint_for_pi_ai(model: dict) -> str:
    base = model["base_url"].rstrip("/")
    # pi-ai explicitly sets Google's apiVersion to "" for custom endpoints:
    # the version must be part of the URL passed to the native SDK.
    if model["protocol"] == "google-generative-ai" and not re.search(r"/v\d+(?:alpha|beta)?$", base):
        return base + "/v1beta"
    return base


def sum_pi_usage(receipts) -> dict:
    """Pi-ai and the DSH pi-ai plugin initialize missing provider counts to zero."""
    total = {}
    for receipt in receipts:
        if not isinstance(receipt, dict) or type(receipt.get("totalTokens")) is not int or receipt["totalTokens"] <= 0:
            return {}
        for name, value in receipt.items():
            if type(value) is int:
                total[name] = total.get(name, 0) + value
    return total


def thinking_for_pi_ai(model: dict) -> str | None:
    effort = model.get("thinking")
    if effort is None:
        return None
    if effort not in {"off", "minimal", "low", "medium", "high", "xhigh", "max"}:
        raise Unsupported(f"Unsupported pi-ai thinking level: {effort}")
    if model["protocol"] != "google-generative-ai" or effort == "off":
        return effort
    if effort == "max":
        raise Unsupported("The native Google provider has no max thinking level")
    # pi-ai chooses Google's level or token-budget API by model ID. Unknown
    # aliases silently receive a dynamic budget (-1) for every named level.
    model_id = model["model"].lower()
    version = re.search(r"gemini(?:-live)?-(\d+)", model_id)
    if ((version and int(version[1]) >= 4)
            or re.search(r"gemini-3(?:\.\d+)?-(?:pro|flash)|gemma-?4", model_id)
            or model_id in {"gemini-flash-latest", "gemini-flash-lite-latest"}):
        return effort
    if effort != "xhigh" and any(s in model["model"] for s in ("2.5-pro", "2.5-flash")):
        return effort
    raise Unsupported(f"Native pi-ai cannot distinguish the requested Google thinking level "
                      f"{effort!r} for model ID {model['model']!r}")


def prepare(req: TargetRequest) -> Invocation:
    protocol = req.model["protocol"]
    if protocol not in {"openai-completions", "openai-responses", "anthropic-messages",
                        "google-generative-ai"}:
        raise Unsupported(f"Pi custom endpoint does not support {protocol}")
    effort = thinking_for_pi_ai(req.model)

    model = {"id": req.model["model"], "input": ["text", "image"]}
    if protocol == "google-generative-ai" and model["id"] in {
        "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash",
    }:
        model["maxTokens"] = 65536
    if effort is not None:
        model["reasoning"] = True
        if effort in {"xhigh", "max"}:
            model["thinkingLevelMap"] = {effort: effort}
    if protocol == "openai-completions" and model["id"].lower().startswith("deepseek"):
        model["compat"] = {"thinkingFormat": "deepseek", "supportsReasoningEffort": True}
    config_dir = req.home / ".pi" / "agent"
    write_private_json(config_dir / "models.json", {"providers": {"hle": {
        "api": protocol, "baseUrl": endpoint_for_pi_ai(req.model), "apiKey": "$HLE_PI_KEY",
        "models": [model],
    }}})
    skills = req.work_dir / ".pi" / "skills"
    materialize_state(req, workspace=req.work_dir, skills_dir=skills,
                      instructions=req.work_dir / "AGENTS.md")
    argv = [req.executable, "--print", "--mode", "json", "--no-session",
            "--provider", "hle", "--model", model["id"]]
    if effort is not None:
        argv.extend(["--thinking", effort])
    if skills.is_dir():
        # Explicit skills also load in fresh project directories without a trust record.
        argv.extend(["--skill", str(skills)])
    argv.extend("@" + str(path) for path in req.images)
    return Invocation(argv, {"PI_CODING_AGENT_DIR": str(config_dir), "PI_OFFLINE": "1",
                             "HLE_PI_KEY": req.api_key}, stdin=req.prompt)


def parse(req: TargetRequest, stdout: str, stderr: str) -> Outcome:
    # Finalized messages contain the complete tool calls/results and authoritative usage.
    # Streaming deltas duplicate these messages (including sometimes very large images).
    events = [event for event in json_lines(stdout)
              if event.get("type") in {"message_end", "auto_retry_end", "agent_settled"}]
    user = next((event["message"] for event in events if event.get("type") == "message_end"
                 and event["message"].get("role") == "user"), {})
    attachments = [part for part in user.get("content", [])
                   if isinstance(part, dict) and part.get("type") == "image" and part.get("data")]
    if len(attachments) != len(req.images):
        raise RuntimeError("Pi did not attach every requested image to the user message")
    assistants = [event["message"] for event in events if event.get("type") == "message_end"
                  and event["message"].get("role") == "assistant"]
    if not assistants or assistants[-1].get("stopReason") != "stop":
        reason = assistants[-1].get("stopReason") if assistants else "missing final response"
        detail = redact((assistants[-1].get("errorMessage") or "") if assistants else stderr,
                        req.api_key)
        raise RuntimeError(f"Pi did not complete the answer: {reason}. {detail[:800]}")
    if any(msg.get("model") != req.model["model"] for msg in assistants):
        raise RuntimeError("Pi reported a different model in the trajectory")
    usage = sum_pi_usage(msg.get("usage") for msg in assistants)
    answer = "".join(part["text"] for part in assistants[-1]["content"]
                     if part.get("type") == "text")
    return Outcome(answer, events, usage, {"model": assistants[-1]["model"],
                                          "attached_images": len(req.images)})
