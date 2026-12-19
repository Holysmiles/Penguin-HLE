"""Load experiment profiles and resolve credentials only for the relevant role."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


DEFAULT_AGENT_TIMEOUT_SEC = 40 * 60
TARGETS = ("penguin", "pi", "dsh", "codex", "claude")


@dataclass
class Profile:
    public: dict
    key: str = field(repr=False)


def _path(value: str, base: Path) -> Path:
    expanded = os.path.expandvars(value)
    if "${" in expanded:
        raise ValueError(f"Set the environment variable referenced by {value}")
    return (base / Path(expanded).expanduser()).resolve()


FIXED_THINKING_PROFILES = {
    ("google-generative-ai", "gemini-4-hydrogen", "medium"),
    ("google-generative-ai", "gemini-3.8-flash", "medium"),
    ("google-generative-ai", "gemini-3.6-flash", "medium"),
    ("google-generative-ai", "gemini-3.5-flash-lite", "medium"),
    ("google-generative-ai", "gemini-3.1-flash-lite", "medium"),
    ("openai-responses", "gpt-6.2-sol", "max"),
}


def _profile(raw: dict, base: Path) -> Profile:
    fields = {"model", "protocol", "base_url", "thinking", "api_key_env", "api_key_file", "hle_file", "hle_route", "pin_thinking"}
    if extra := raw.keys() - fields:
        raise ValueError(f"Unknown model profile fields: {sorted(extra)}")
    public = {k: raw[k] for k in ("model", "protocol", "thinking") if k in raw}
    if "pin_thinking" in raw:
        if type(raw["pin_thinking"]) is not bool:
            raise ValueError("pin_thinking must be a boolean")
        if raw["pin_thinking"]:
            if (raw.get("protocol"), raw.get("model"), raw.get("thinking")) not in FIXED_THINKING_PROFILES:
                raise ValueError("Unsupported fixed thinking profile")
            public["pin_thinking"] = True
    url = raw.get("base_url", "")
    key = os.environ.get(raw.get("api_key_env", ""), "")
    if "api_key_file" in raw:
        if "hle_file" in raw:
            raise ValueError("Choose either api_key_file or hle_file for a profile")
        if not key:
            key = _path(raw["api_key_file"], base).read_text(encoding="utf-8").strip()
            if not key or any(char.isspace() for char in key):
                raise ValueError("Expected a single API key in api_key_file")
    if "hle_file" in raw:
        contents = _path(raw["hle_file"], base).read_text(encoding="utf-8")
        lines = [line.strip() for line in contents.splitlines() if line.strip()]
        if len(lines) < 2 or any(urlsplit(u).scheme not in {"https", "http"} for u in lines[1:]):
            raise ValueError("Expected a credential followed by endpoint URLs in hle_file")
        if url:
            raise ValueError("Choose either hle_file with hle_route or an explicit base_url")
        key = key or lines[0]
        route = raw.get("hle_route", "").strip("/")
        if not route:
            raise ValueError("Set hle_route for a multi-endpoint hle_file")
        matches = [u for u in lines[1:] if urlsplit(u).path.rstrip("/").split("/")[-1] == route]
        if len(matches) != 1:
            raise ValueError(f"Expected one endpoint for route {route}")
        url = matches[0]
    if not public.get("model") or not public.get("protocol"):
        raise ValueError("Each profile requires model and protocol")
    url = os.path.expandvars(url).rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Use an HTTP(S) base_url without embedded credentials, query or fragment")
    if not key:
        raise ValueError(f"Missing credential for model {public['model']} (check api_key_env, api_key_file or hle_file)")
    public["base_url"] = url
    return Profile(public, key)


def model_route_names(cfg: dict, name: str, target: str) -> tuple[str, str]:
    """Select Target and fixed Penguin Optimizer profiles without opening any credentials."""
    if target not in TARGETS:
        raise ValueError(f"Unknown Target: {target}")
    routes = cfg.get("model_routes", {})
    if not isinstance(routes, dict):
        raise ValueError("model_routes must be an object keyed by logical model")
    if name not in routes:
        if name not in cfg["profiles"]:
            raise ValueError(f"Unknown model or profile: {name}")
        return name, name

    route = routes[name]
    route_fields = {"optimizer", "default", "targets", "allow_mixed_models"}
    if not isinstance(route, dict) or "optimizer" not in route or route.keys() - route_fields:
        raise ValueError(f"Set optimizer and optional default/targets/allow_mixed_models for model_routes.{name}")
    allow_mixed_models = route.get("allow_mixed_models", False)
    if type(allow_mixed_models) is not bool:
        raise ValueError(f"model_routes.{name}.allow_mixed_models must be a boolean")
    targets = route.get("targets", {})
    if not isinstance(targets, dict) or targets.keys() - set(TARGETS):
        raise ValueError(f"Invalid target overrides for model_routes.{name}")
    optimizer = route["optimizer"]
    default = route.get("default", optimizer)
    profiles = cfg["profiles"]
    for profile_name in (optimizer, default, *targets.values()):
        if not isinstance(profile_name, str) or profile_name not in profiles:
            raise ValueError(f"Unknown route profile {profile_name!r} for {name}")
        profile = profiles[profile_name]
        if not profiles[optimizer].get("model"):
            raise ValueError(f"Set the model ID on the Optimizer profile for {name}")
        if not allow_mixed_models and any(
            k in profile and profile[k] != profiles[optimizer].get(k) for k in ("model", "thinking")
        ):
            raise ValueError(f"{name}: Target and Optimizer routes must use the same model ID and thinking level")
    return targets.get(target, default), optimizer


def model_profiles(cfg: dict, name: str, target: str) -> tuple[dict, dict]:
    """Inherit Target model identity and effort while keeping transport credentials separate."""
    target_name, optimizer_name = model_route_names(cfg, name, target)
    route = cfg.get("model_routes", {}).get(name, {})
    default_name = route.get("default", optimizer_name) if isinstance(route, dict) else optimizer_name
    base_target = cfg["profiles"][default_name]
    optimizer = cfg["profiles"][optimizer_name]
    identity = {k: base_target[k] for k in ("model", "thinking") if k in base_target}
    return {**identity, **cfg["profiles"][target_name]}, optimizer


@dataclass
class Experiment:
    target: str
    model: Profile
    judge: Profile | None
    runtime: dict
    optimizer: dict
    dataset: Path
    config_dir: Path
    logical_model: str
    optimizer_profile: dict = field(repr=False)
    allow_mixed_models: bool = False

    def optimizer_model(self) -> Profile:
        """Only the training stage needs the Optimizer's credential."""
        return _profile(self.optimizer_profile, self.config_dir)

    @classmethod
    def load(cls, path: Path, target: str | None, model: str | None, judge: str | None = None,
             *, require_judge: bool = True) -> Experiment:
        cfg = json.loads(path.read_text())
        selected = target or cfg["target"]
        logical_model = model or cfg["model"]
        target_profile, optimizer_profile = model_profiles(cfg, logical_model, selected)
        profiles = cfg["profiles"]
        runtime = dict(cfg["runtime"])
        runtime["timeout"] = int(runtime.get("timeout", DEFAULT_AGENT_TIMEOUT_SEC))
        if not runtime.get("docker_image") or runtime["timeout"] <= 0:
            raise ValueError("Set a runtime.docker_image and positive timeout")
        optimizer = dict(cfg.get("optimizer", {}))
        judge_profile = _profile(profiles[judge or cfg["judge"]], path.parent) if require_judge else None
        route = cfg.get("model_routes", {}).get(logical_model, {})
        return cls(selected, _profile(target_profile, path.parent), judge_profile, runtime, optimizer,
                   _path(cfg["dataset"], path.parent), path.parent, logical_model, optimizer_profile,
                   allow_mixed_models=route.get("allow_mixed_models", False))
