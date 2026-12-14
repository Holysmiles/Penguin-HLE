"""Pin upstream files and import a bounded, non-executable-on-host Skill tree."""
import gzip
import io
from pathlib import Path
import re
import tarfile

from agents.agent_state import state_digest
from .rsiagent import ARCHIVE_SHA, SKILL, require, sha

ALLOWED = ("SKILL.md", "scripts/demo.py", "scripts/rsi.py", "scripts/practice_journal.py")
PRIVATE = re.compile(r"hle-[a-f0-9]{16,}|/work/|/bridge/|/toolkit/|VERIFIER-ONLY|"
                     r"reference\.json|grading\.json|sk-[a-zA-Z0-9_-]{16,}|\[REDACTED\]", re.I)


def stage_toolkit(archive, toolkit):
    data = archive.read_bytes()
    require(sha(data) == ARCHIVE_SHA, "Unexpected RSIAgent toolkit digest")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as src:
        for name in ALLOWED:
            item = src.getmember("package/skills/rsiagent/" + name)
            require(item.isfile(), "Invalid plugin entry")
            dest = toolkit / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(src.extractfile(item).read())


def read_text(path, remaining):
    require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1
            and path.stat().st_size <= remaining, "Invalid file or size limit exceeded")
    data = path.read_bytes()
    require(b"\0" not in data and data.strip(), "Empty or binary material")
    return data.decode("utf-8")


def export_skill(work, state, questions):
    # The container has exited. Check every ancestor before looking at children.
    root = work
    for part in ("export", "skills", "hle-solver"):
        root = root / part
        require(not root.is_symlink() and root.is_dir(), "Invalid export path")
    remaining = 512 * 1024
    payload = {}
    for n, path in enumerate(root.rglob("*")):
        rel = path.relative_to(root)
        require(n < 128 and len(rel.parts) <= 6 and not path.is_symlink()
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", path.name),
                "Invalid export entry")
        if path.is_dir():
            continue
        require(len(payload) < 64 and path.suffix in {".md", ".py", ".json"}
                and path.name.lower() not in {"agents.md", "sitecustomize.py", "usercustomize.py"}
                and (path.name.lower() != "skill.md" or rel.as_posix() == "SKILL.md"),
                "Unsupported Skill file")
        text = read_text(path, remaining)
        normalized = " ".join(text.lower().split())
        require(not PRIVATE.search(text) and not any(i.lower() in normalized for i in questions),
                "Private training material in export")
        for question in questions.values():
            body = " ".join(question.lower().split())
            require(len(body) < 96 or body[:96] not in normalized, "Copied question in export")
        payload[rel] = text.encode()
        remaining -= len(payload[rel])
    require(Path("SKILL.md") in payload, "Missing SKILL.md")
    main = payload[Path("SKILL.md")].decode()
    front, marker, body = main[4:].partition("\n---")
    require(main.startswith("---\n") and marker and body.strip()
            and re.search(r"""^name:\s*['"]?hle-solver['"]?\s*$""", front, re.M)
            and re.search(r"^description:[ \t]*\S", front, re.M), "Invalid Skill metadata or empty instructions")
    for name, data in payload.items():
        target = state / Path(SKILL).parent / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o644)
    return state_digest(state)


def pack_tar(state, output):
    """Portable skills/ subtree only. Host execution and training logs are excluded."""
    state_digest(state)
    with output.open("xb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for path in sorted(state.rglob("*")):
                if path.is_file():
                    info = tarfile.TarInfo(path.relative_to(state).as_posix())
                    info.size = path.stat().st_size
                    info.mode = 0o644
                    with path.open("rb") as f:
                        tar.addfile(info, f)
