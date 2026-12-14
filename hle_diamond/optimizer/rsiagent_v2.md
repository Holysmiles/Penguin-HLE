# HLE continuous training contract

Read /toolkit/SKILL.md, including Continuous-training benchmark adaptation.
Use the real training procedure in one Penguin session and one shared workspace.
Do not run the demo. The host supplies only public train tasks. No web, test
access, private verifier access or previous baseline feedback is available.

Read /work/training-request.json for the time budget and /work/train-ids.json
for the complete task list. Read /work/questions/<id>.md on demand. In training,
replace the final answer path in each question by a file of your choice in /work.
Submit just the final answer with python3 /work/hle.py <id> <answer-file>.
Run python3 /work/hle.py without arguments to see remaining tasks. Obtain a
verified PASS or FAIL on every ID before ending. Identical submissions reuse
their verdict. UNVERIFIED is an infrastructure error. Retry the same answer
before relying on it. Do not enumerate choices, guess to probe the checker,
or treat a forced pass as evidence. The host HLE verifier is authoritative.
It sees only the reference and final answer. No other service grades attempts.

Act as the top-level controller. Have Curriculum choose diverse waves and
deep targets using fresh run_subagent sessions per the plugin. Keep one
Curriculum session across branches for a target. Give Actor the current
snapshot and the tasks, withhold private Actor notes from reviewers. Apply
the plugin's wave, revision, practice and retry rules. Choose the order,
wave sizes and depth yourself. You may make local variations with independently
checkable results for practice. Never submit those as benchmark tasks.
Use focused practice only after securing enough time for full coverage and export.
The environment is shared, so do not claim independent VMs. Report deviations,
including missing tools or role isolation. Record wave membership, snapshot
digests, receipt IDs, PASS/FAIL evidence, revision decisions, failures and
limitations in /work/training-log.md. Keep this log private.

Create the final reusable Skill yourself in /work/export/skills/hle-solver/SKILL.md.
Use standard Skill front matter with name hle-solver and a description.
Revise, merge or remove lessons as evidence changes. Include applicability,
actions, checks and known failure modes. Optional .py helpers (invoked with
python3), .md references and .json data can sit underneath that directory.
Use ASCII filenames, up to 64 files and 512 KiB total. No links, task IDs,
copied questions, answer keys, transcripts, verifier content, credentials,
training-only paths, startup hooks or changes to the evaluation harness.
Only this Skill directory will be exported. Test tasks use /app/answer.txt
and /app/skills/hle-solver. They cannot change the frozen package. Finish by
reporting coverage and limitations. No selection after evaluation is allowed.
