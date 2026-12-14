"""Read-only sampling of untrusted drafts. No snapshot is ever a training input."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
import zipfile

# Bounds apply only to diagnostic copies, never to a model's actual submission.
MAX_BYTES = 32 * 1024 * 1024
MAX_FILES = 512
MIN_FREE = 1024 ** 3
SLOTS = 3
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def submission(workspace):
    """Pin both directories before scanning. Never dereference a model-created link."""
    source = os.open(workspace, DIR_FLAGS)
    try:
        root = os.open("submission", DIR_FLAGS, dir_fd=source)
        try:
            yield root
        finally:
            os.close(root)
    finally:
        os.close(source)


def draft_stats(workspace, ids):
    result = {"answer_files": 0, "skill_bytes": 0, "last_write": 0}
    try:
        with submission(workspace) as root:
            for part, names in (("answers", [k + ".txt" for k in ids]), ("skill", ["SKILL.md"])):
                try:
                    directory = os.open(part, DIR_FLAGS, dir_fd=root)
                except FileNotFoundError:
                    continue
                try:
                    for name in names:
                        if Path(name).name != name:
                            continue
                        try:
                            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                        except FileNotFoundError:
                            continue
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            continue
                        result["last_write"] = max(result["last_write"], info.st_mtime)
                        if part == "answers":
                            result["answer_files"] += int(info.st_size > 0)
                        else:
                            result["skill_bytes"] = info.st_size
                finally:
                    os.close(directory)
    except FileNotFoundError:
        pass
    except OSError:
        result["unavailable"] = True
    return result


def _copy(source, name, remaining):
    before = os.stat(name, dir_fd=source, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > remaining:
        return None
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=source)
    with os.fdopen(fd, "rb") as f:
        if not os.path.samestat(before, os.fstat(fd)):
            return None
        data = f.read(before.st_size + 1)
        after = os.fstat(fd)
        if len(data) != before.st_size or before.st_mtime_ns != after.st_mtime_ns or after.st_nlink != 1:
            return None
        return data


def archive_drafts(workspace, ops, ids, header_sha):
    """Rotate three bounded 0600 ZIPs outside the bind mounts. Never execute or unpack."""
    if shutil.disk_usage(ops).free < MIN_FREE:
        return {"skipped": "low_disk"}
    dest = ops / "drafts"
    dest.mkdir(mode=0o700, exist_ok=True)
    allowed = {k + ".txt" for k in ids}
    index = []
    size = skipped = visited = 0
    with submission(workspace) as root, tempfile.TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / "snapshot.zip"
        with path.open("xb") as raw, zipfile.ZipFile(raw, "w", allowZip64=False) as z:
            os.fchmod(raw.fileno(), 0o600)
            for part in ("answers", "skill"):
                for directory, folders, files, fd in os.fwalk(part, dir_fd=root, follow_symlinks=False):
                    rel = Path(directory)
                    visited += 1
                    if visited > MAX_FILES:
                        skipped += 1
                        break
                    if part == "answers" or len(rel.parts) >= 16:
                        skipped += len(folders)
                        folders.clear()
                    for name in sorted(files):
                        visited += 1
                        if visited > MAX_FILES:
                            skipped += 1
                            break
                        if part == "answers" and name not in allowed:
                            continue
                        try:
                            data = _copy(fd, name, MAX_BYTES - size)
                        except OSError:
                            data = None
                        if data is None:
                            skipped += 1
                            continue
                        # A model-chosen name must never become an extraction path.
                        key = f"private/{len(index):04d}"
                        z.writestr(key, data)
                        index.append({"name": str(rel / name), "member": key,
                                      "sha256": hashlib.sha256(data).hexdigest()})
                        size += len(data)
            if not index:
                return {"files": 0, "omitted": skipped}
            z.writestr("manifest.json", json.dumps({"diagnostic_only": True, "at": time.time(),
                       "run_sha256": header_sha, "files": index, "omitted": skipped}))
        slots = [dest / f"draft-{i}.zip" for i in range(SLOTS)]
        target = min(slots, key=lambda p: p.stat().st_mtime_ns if p.exists() else -1)
        path.replace(target)
        return {"slot": target.name, "files": len(index), "bytes": size, "omitted": skipped}
