"""Re-audit completed continuous training and its paired test without model access."""
import argparse
import json
from pathlib import Path

from ..experiment import comparison, read
from .rsiagent import require
from .rsiagent_v2 import ATTEMPT, METHOD, VARIANT, verify_export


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
    cases = report["pairs"]
    warnings = []
    if not meta["subagent_calls"]:
        warnings.append("No run_subagent calls observed. Review curriculum and deviations before reporting.")
    return {"method": METHOD, "variant": VARIANT, "state_sha256": frozen["state_sha256"],
            "train_ids": len(header["ids"]), "test_ids": len(cases), "repeat": 1,
            "initial_correct": report["initial"]["correct"], "frozen_correct": report["frozen"]["correct"],
            "wrong_to_right": sum(r["initial"] == 0 and r["frozen"] == 1 for r in cases),
            "right_to_wrong": sum(r["initial"] == 1 and r["frozen"] == 0 for r in cases),
            "gain_pp": report["gain_percentage_points"], "warnings": warnings,
            **{k: meta[k] for k in ("plugin_reads", "subagent_calls", "verified_answers",
                                     "session_wall_sec", "locked_wall_sec", "tar_sha256")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("initial", type=Path)
    args = parser.parse_args()
    result = audit(args.output / METHOD, args.initial, args.output / ("test-" + METHOD),
                   args.output / ("compare-" + METHOD + ".json"))
    print(json.dumps(result, indent=2))
