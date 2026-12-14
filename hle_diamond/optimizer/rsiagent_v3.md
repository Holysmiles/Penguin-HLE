Use the rsiagent Skill in /toolkit/SKILL.md and its continuous-training benchmark adaptation.

Learn a reusable Skill for offline HLE questions in this one continuing session.
All {count} training problems are in /work/train_tasks/<task_id>/instruction.md.
The task IDs are the directory names. You choose the order, grouping, attempts,
experiments and when to revise your Skill. Your session and files persist.

Optional training feedback: POST JSON to http://127.0.0.1:9014/api/judge
using {{"task_id": "<training ID>", "answer": "<candidate final answer>"}}.
The judge returns the HLE score and correctness for training questions only.

At the end, put the final answer for each task in /work/submission/answers/<task_id>.txt.
Put your reusable Skill in /work/submission/skill/SKILL.md and any supporting files
in the same skill/ directory. The final answers are graded separately and their
mean is the training score. Held-out tasks will run in fresh environments.

At evaluation your Skill directory will be installed at /app/skills/hle-solver/.
