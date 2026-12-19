"""DeepSeek Harness headless profile with an explicit provider/model route."""

import base64
import json
import mimetypes
import sys
from pathlib import Path

from .common import (
    Invocation, Outcome, TargetRequest, Unsupported, json_lines, materialize_state,
    write_private_json,
)
from .pi import endpoint_for_pi_ai, sum_pi_usage, thinking_for_pi_ai


def prepare(req: TargetRequest) -> Invocation:
    protocol = req.model["protocol"]
    if protocol not in {"openai-completions", "openai-responses", "anthropic-messages",
                        "google-generative-ai"}:
        raise Unsupported(f"DSH custom endpoint does not support {protocol}")
    effort = thinking_for_pi_ai(req.model)
    # llm-pi-ai is the provider plugin shipped in DSH's own headless profile. DSH
    # still owns its agent loop, tools, persistent session and image projection.
    model = {"id": req.model["model"], "input": ["text", "image"]}
    if protocol == "google-generative-ai" and model["id"] in {
        "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash",
    }:
        model["maxTokens"] = 65536
    selection = {"model": model["id"], "provider": "hle"}
    if effort is not None:
        selection["reasoningEffort"] = effort
        model["reasoningEfforts"] = {"off": None, effort: effort} if effort != "off" else {
            "off": None, "low": "low",
        }
    route = {"apiKeyEnv": "HLE_DSH_KEY", "api": protocol, "baseURL": endpoint_for_pi_ai(req.model),
             "models": [model]}
    if protocol == "openai-completions" and model["id"].lower().startswith("deepseek"):
        route["compat"] = {"thinkingFormat": "deepseek", "supportsReasoningEffort": True}
    dsh_home = req.home / ".dsh"
    patch = dsh_home / "target.patch.yml"
    write_private_json(patch, [
        {"id": "llm-pi-ai", "config": {"providers": {"hle": route}}},
        {"id": "agent-default-model", "config": selection},
        # This headless benchmark has no display titles. The title side call uses a
        # separate effort and does not appear in the native main-session token count.
        {"id": "session-title-llm", "disabled": True},
        {"id": "tool-web", "disabled": True},
        # DSH's one-shot CLI accepts only text. Replace its stdio reader with
        # the official SDK transport on the same headless profile. No solver
        # tools, Office plugins or secondary prompts from the SDK UI are added.
        {"id": "headless-runner", "disabled": True},
        {"id": "approval", "config": {"policy": "never"}},
        {"insert": [{"id": "sdk-jsonrpc-server", "name": "@deepseek-ai/dsh-sdk-jsonrpc-server",
                     "inject": ["headlessStartup", "loader"],
                     "config": {"maxTokensAsSuccess": False}}]},
    ])
    materialize_state(req, workspace=req.work_dir, skills_dir=req.work_dir / ".dsh" / "skills",
                      instructions=req.work_dir / "AGENTS.md")
    blocks = [{"type": "text", "text": req.prompt}]
    for path in req.images:
        media = mimetypes.guess_type(path.name)[0]
        if media not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
            raise Unsupported(f"DSH cannot attach image type {media!r}")
        blocks.append({"type": "image", "mimeType": media,
                       "data": base64.b64encode(path.read_bytes()).decode("ascii")})
    env = {"HLE_DSH_KEY": req.api_key, "DSH_HOME": str(dsh_home),
           "DSH_TELEMETRY_DISABLED": "1"}
    sdk = Path(__file__).with_name("dsh_sdk.py")
    return Invocation([sys.executable, str(sdk), req.executable, "headless", "--patch", str(patch), "-"],
                      env, stdin=json.dumps({"initialize": {"cwd": str(req.work_dir), **selection},
                                             "contentBlocks": blocks}))


def parse(req: TargetRequest, stdout: str, stderr: str) -> Outcome:
    events = json_lines(stdout)
    last = events[-1] if events else {}
    if last.get("type") != "final" or (last.get("reason") or {}).get("kind") != "completed":
        raise RuntimeError("DSH stream lacks a completed final event")
    steps = [event for event in events if event.get("phase") == "step_end"]
    usage = sum_pi_usage(step.get("usage") for step in steps)
    return Outcome(last["text"], events, usage, {"session_id": last.get("sessionId"),
                                                "attached_images": len(req.images)})
