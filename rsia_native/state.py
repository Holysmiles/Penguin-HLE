"""Construct TRAIN_TAR and FROZEN_TAR as in penguin-harness-benchmark PR 53."""
from pathlib import Path
import hashlib
import io
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
UPSTREAM = BASE / "penguin-harness-benchmark"
ADAPTER = UPSTREAM / "agents"
REVISION = "0645eeca6a747a24ed25941b5d56cadb1454f100"
BUNDLE = UPSTREAM / "bundles/penguin-cli-0.2.20-node-24.18.0-linux-x86_64.tar.gz"
PLUGIN = BASE / "rsi-toolkits/kebbboy-rsiagent-0.2.0.tgz"
PLUGIN_SHA = "a31ec8b3914fce3bd2a4bf149fe9016de7742982f780e881b37c6d3dbd5afd97"
STOCK = ROOT / "jobs/rsia-setup/stock"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def add(tar, name, data, mode=0o644):
    info = tarfile.TarInfo(name)
    info.mode = mode
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def instructions(tar, extra):
    # The stock default_agent in the pinned 0.2.20 installation has an empty AGENTS.md.
    # Penguin seeds AGENTS.md over any partial State if system_config.yaml is missing.
    if not (STOCK / "system_config.yaml").is_file():
        raise ValueError("Run bash rsia_native/stock.sh to seed the stock default_agent")
    for member in sorted(STOCK.rglob("*")):
        if member.is_file() and member.name not in {"AGENTS.md", ".vault.toml"}:
            tar.add(member, arcname=member.relative_to(STOCK).as_posix(), recursive=False)
    base = (STOCK / "AGENTS.md").read_bytes()
    if base.strip():
        raise ValueError("Expected the stock 0.2.20 AGENTS.md, found local customization")
    add(tar, "AGENTS.md", base + b"\n" + extra + b"\n")


def train_tar(path):
    if sha(PLUGIN) != PLUGIN_SHA:
        raise ValueError("Unexpected plugin archive")
    with tarfile.open(PLUGIN, "r:gz") as src, tarfile.open(path, "x:gz") as dest:
        instructions(dest, b"Use the rsiagent Skill and its continuous-training benchmark adaptation.")
        for item in src:
            if item.isfile() and item.name.startswith("package/skills/rsiagent/"):
                add(dest, item.name.removeprefix("package/"), src.extractfile(item).read(), item.mode)


def freeze(skill, path):
    # No conversion, rule extraction or extension allowlist. The submission stays private.
    if skill.is_symlink() or not skill.is_dir() or skill.parent.is_symlink():
        raise ValueError("Expected an exported Skill directory")
    entries = sorted(skill.rglob("*"))
    if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in entries):
        raise ValueError("Non-portable link or special file in exported Skill")
    if not (skill / "SKILL.md").read_bytes().strip():
        raise ValueError("Empty Skill")
    with tarfile.open(path, "x:gz") as dest:
        instructions(dest, b"Use the hle Skill for this task without editing it or its supporting files.")
        for item in entries:
            if item.is_file():
                dest.add(item, arcname="skills/hle/" + item.relative_to(skill).as_posix(), recursive=False)
