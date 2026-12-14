"""Re-audit completed continuous training and its paired test without model access."""
import argparse
import json
from pathlib import Path

from ..experiment import comparison, read
from .rsiagent import require
from .rsiagent_v3 import ATTEMPT, METHOD, VARIANT, verify_export


def observe_tools(root):
    """Descriptive evidence only. Other invocation styles need manual trace review."""
    logs = root / "engine/penguin-logs"
    main = read(logs / "penguin-outcome.json").get("session_id")
    reads, branches = set(), set()
    for trace in (logs / "penguin/traces").rglob("*.jsonl"):
        session = None
        with trace.open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                data = event.get("payload") or {}
                if event.get("type") == "session_meta":
                    session = data.get("session_id")
                call = data.get("tool_call_id")
                if not main or session != main or not call:
                    continue
                if data.get("type") == "tool_call" and data.get("name") == "run_subagent":
                    branches.add(call)
                if (data.get("type") == "tool_call_output" and data.get("status") == "completed"
                        and "Continuous-training benchmark adaptation" in str(data.get("output"))):
                    reads.add(call)
    return {"main_tool_outputs_with_plugin_heading": len(reads), "main_subagent_calls": len(branches)}


def audit(train, initial, test, paired):
    frozen = read(train / "frozen.json")
    verify_export(train, frozen)
    header = read(train / "run.json")
    held = read(test / "run.json")
    require(header["settings"]["variant"] == VARIANT
            and held["method"] == METHOD and held["fixed"] == frozen["fixed"]
            and held["state_sha256"] == frozen["state_sha256"]
            and held["optimizer_model"] == frozen["optimizer_model"]
            and not set(held["ids"]).intersection(header["ids"]), "Unexpected condition or training overlap")
    report = comparison(initial, test)
    require(report == read(paired), "Stored paired comparison changed")
    require(report["initial"] == read(initial / "summary.json")
            and report["frozen"] == read(test / "summary.json"), "Summary differs from case data")
    meta = read(train / ATTEMPT / "result.json")
    evidence = {}
    if policy := header["settings"].get("gemini_policy"):
        from .gemini_medium import audit_levels
        require(held.get("gemini_policy") == policy, "Gemini policy mismatch")
        engine = train / ATTEMPT / "engine"
        evidence["gemini_medium"] = {
            "train": audit_levels(engine / "gemini-medium.jsonl", len(read(engine / "penguin-logs/model-requests.json"))),
            "test": audit_levels(test / "gemini-medium.jsonl")}
    cases = report["pairs"]
    return {**evidence, "method": METHOD, "variant": VARIANT, "state_sha256": frozen["state_sha256"],
            "train_ids": len(header["ids"]), "test_ids": len(cases), "repeat": 1,
            "initial_correct": report["initial"]["correct"], "frozen_correct": report["frozen"]["correct"],
            "wrong_to_right": sum(r["initial"] == 0 and r["frozen"] == 1 for r in cases),
            "right_to_wrong": sum(r["initial"] == 1 and r["frozen"] == 0 for r in cases),
            "gain_pp": report["gain_percentage_points"], "observations": observe_tools(train / ATTEMPT),
            **{k: meta[k] for k in ("submitted_train", "feedback_requests", "session_wall_sec",
                                    "final_grading_sec", "training_elapsed_sec", "plugin_sha256")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("initial", type=Path)
    args = parser.parse_args()
    result = audit(args.output / METHOD, args.initial, args.output / ("test-" + METHOD),
                   args.output / ("compare-" + METHOD + ".json"))
    print(json.dumps(result, indent=2))
