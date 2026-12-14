"""Container CLI. The controller, budget, evidence and receipts stay on the host."""
import json
from pathlib import Path
import socket
import sys


def main():
    payload = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) == 2 else {"action": "status"}
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect("/bridge/rollout.sock")
        conn.sendall(json.dumps(payload, allow_nan=False).encode() + b"\n")
        conn.shutdown(socket.SHUT_WR)
        with conn.makefile("r", encoding="utf-8") as response:
            reply = json.load(response)
    if "error" in reply:
        sys.exit(reply["error"])
    if "rows" in reply:
        dest = Path("/work/records") / (reply["source"] + ".json")
        dest.write_text(json.dumps(reply.pop("rows"), ensure_ascii=False))
        reply["observations"] = str(dest)
    print(json.dumps(reply, ensure_ascii=False))


if __name__ == "__main__":
    main()
