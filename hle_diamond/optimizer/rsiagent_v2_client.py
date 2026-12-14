"""Unprivileged client in the continuous training container."""
import argparse
import json
import socket
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="?")
    parser.add_argument("answer_file", nargs="?", type=Path)
    args = parser.parse_args()
    if bool(args.task) != bool(args.answer_file):
        parser.error("Pass both the training ID and a file containing the final answer")
    request = {"action": "status"}
    if args.task:
        request = {"action": "grade", "id": args.task, "answer": args.answer_file.read_text().strip()}
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect("/bridge/rollout.sock")
        sock.sendall(json.dumps(request).encode() + b"\n")
        sock.shutdown(socket.SHUT_WR)
        with sock.makefile("r", encoding="utf-8") as stream:
            reply = json.load(stream)
    if "error" in reply:
        raise SystemExit(reply["error"])
    print(json.dumps(reply))


if __name__ == "__main__":
    main()
