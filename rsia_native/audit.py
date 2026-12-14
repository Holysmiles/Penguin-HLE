"""Read-only verification of the three Harbor jobs. No training decisions."""
import argparse
import json
from pathlib import Path
import tarfile
from .state import REVISION, sha


def read(p):
    return json.loads(p.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit(root):
    meta = read(root / "condition.json")
    check(meta["adapter"] == REVISION, "Unexpected PenguinAgent")
    check(sha(root / "FROZEN.tar.gz") == read(root / "selection.json")["state_sha256"],
          "Frozen Agent State has changed")
    train, held = meta["train_ids"], meta["test_ids"]
    check(not set(train) & set(held), "Overlapping split")
    result = {}
    for phase in ("train", "baseline", "frozen"):
        expected = train if phase == "train" else held
        trials = sorted((root / "jobs" / phase).glob("*/result.json"))
        check(len(trials) == (1 if phase == "train" else len(held)), "Incomplete " + phase)
        scores, prompts = {}, 0
        for path in trials:
            trial = read(path)
            check(not trial.get("exception_info"), "Harbor trial error: " + str(path))
            agent = trial["agent_result"]["metadata"]
            check(agent["max_turns"] == -1 and agent["penguin_version"] == "0.2.20"
                  and agent["thinking"] == meta["thinking"] and agent["model_id"] == meta["model"]
                  and agent["run_timeout_sec"] == meta["train_timeout" if phase == "train" else "test_timeout"]
                  and agent["agent_state"] == ("stock" if phase == "baseline" else "custom"),
                  "Unexpected agent settings: " + str(path))
            observed = read(path.parent / "verifier/scores.json")
            check(set(observed) == (set(train) if phase == "train" else {trial["task_name"]}),
                  "Task/receipt mismatch")
            check(not set(observed) & scores.keys() and all(v in (0, 1) for v in observed.values()),
                  "Duplicate case or invalid score")
            check(abs(trial["verifier_result"]["rewards"]["reward"] - sum(observed.values()) / len(observed)) < 1e-9,
                  "Harbor reward differs from HLE scores")
            scores.update(observed)
            for key, mark in observed.items():
                receipts = list((root / "receipts" / phase / "final" / key).glob("*.json"))
                check(len(receipts) == 1 and read(receipts[0])["grade"]["reward"] == mark,
                      "Wrong final grade: " + key)
            # Measure actual delivery rather than deciding how the learner uses a Skill.
            for trace in (path.parent / "agent/penguin/traces").rglob("*.jsonl"):
                with trace.open() as stream:
                    item = json.loads(stream.readline())["payload"]
                if item.get("session_id") == agent["session_id"]:
                    prompt = item["system_prompt"]
                    marker = {"train": "continuous-training benchmark adaptation",
                              "frozen": "Use the hle Skill for this task without editing it"}.get(phase)
                    if marker:
                        check(marker in prompt, "Agent State instructions missing from the actual session")
                    else:
                        check("Use the hle Skill for this task without editing it" not in prompt,
                              "Unexpected frozen instruction in baseline")
                    prompts += 1
                    break
        check(prompts == len(trials), "Missing top-level session records")
        check(scores == read(root / f"{phase}.json") and set(scores) == set(expected), "Score set mismatch")
        result[phase] = {"trials": len(trials), "submitted": len(scores), "correct": sum(scores.values()),
                         "session_prompts": prompts}
    skill = next((root / "jobs/train").glob("*/artifacts/submission/skill"))
    with tarfile.open(root / "FROZEN.tar.gz") as tar:
        for path in skill.rglob("*"):
            if path.is_file():
                name = "skills/hle/" + path.relative_to(skill).as_posix()
                check(tar.extractfile(name).read() == path.read_bytes(), "Exported Skill changed")
    a, b = (read(root / (phase + ".json")) for phase in ("baseline", "frozen"))
    paired = read(root / "compare.json")
    check(paired["pairs"] == [{"id": i, "initial": a[i], "frozen": b[i]} for i in held]
          and paired["initial"] == sum(a.values()) and paired["frozen"] == sum(b.values())
          and paired["ids"] == len(held)
          and paired["gain_pp"] == (sum(b.values()) - sum(a.values())) * 100 / len(held),
          "Paired comparison differs")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    print(json.dumps(audit(p.parse_args().output), indent=2))
