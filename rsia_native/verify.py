"""Harbor verifier. Grade exported answers only, independently of optional feedback."""
import json
from pathlib import Path
import socket


def grade(key, answer, ticket):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect("/run/hle-model/judge.sock")
        sock.sendall(json.dumps(dict(task_id=key, answer=answer, ticket=ticket)).encode() + b"\n")
        with sock.makefile("rb") as stream:
            reply = json.load(stream)
    if reply.get("score") not in (0, 1):
        raise ValueError("HLE grading unavailable for " + key)
    return reply["score"]


def read_file(path):
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to("/app"):
        return ""
    return path.read_text().strip()


def main():
    config = json.loads(Path("/tests/tasks.json").read_text())
    output = Path("/logs/verifier")
    scores = {}
    for key, ticket in config["tasks"].items():
        if config["train"]:
            answer = read_file(Path("/app/submission/answers") / (key + ".txt"))
        else:
            answer = read_file(Path("/app/answer.txt"))
        scores[key] = grade(key, answer, ticket)
    reward = sum(scores.values()) / len(scores)
    if config["train"] and not read_file(Path("/app/submission/skill/SKILL.md")):
        reward = 0
    (output / "scores.json").write_text(json.dumps(scores))
    (output / "reward.txt").write_text(str(reward))


if __name__ == "__main__":
    main()
