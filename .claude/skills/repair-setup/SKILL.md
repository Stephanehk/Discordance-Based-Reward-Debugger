---
name: repair-setup
description: Step 0+1 of the Discordance-Based Reward Debugger. Launches the web UI, works out whether this task needs real trajectories (runnable env + Python reward) or abstract text trajectories (reward written in natural language, or a language-model / agentic policy), records that mode for the workspace, then sets up the environment and reward for that mode. Invoke when the user is starting a new repairer session.
---

# /repair-setup — router: launch, detect the trajectory mode, hand off

Every workspace runs in one of two **trajectory modes** (see `CLAUDE.md` →
"Trajectory modes"):

- **concrete** — a runnable Gym/Gymnasium environment and a Python reward;
  trajectories are real rollouts. Followed in `concrete.md` (this folder).
- **abstract** — the reward is written in natural language, **or** the
  policy is a language model / agentic system; trajectories are short text
  descriptions Claude writes and scores. Followed in `abstract.md`.

This file does the mode-independent part (launch, workspace, detection)
and then hands off to exactly one of those two files. Both modes use the
web UI — every user-facing message goes through `python -m web_ui.cli
post`, every question through `python -m web_ui.cli ask`. **Do not** call
the `AskUserQuestion` tool. Never say "concrete" / "abstract" / "mode" to
the user — use the plain-language names in
`prompts/trajectory_mode_detection.md`.

## Step 0a — launch the web UI (must come first)

```bash
python -m web_ui.cli launch
python -m web_ui.cli clear
```

Then print, **in the terminal only**, a single one-line hint:

> Open http://127.0.0.1:8000 — the rest of the session happens there.

## Step 0b — resolve the workspace

- `WORKSPACE = args` if provided, else read `.current_workspace`, else ask
  on the website:
  ```bash
  python -m web_ui.cli ask --prompt "Which workspace name do you want to use? (kebab-case, e.g. hopper, coding-agent, my-task)" --input text
  ```
- `WORKSPACE_DIR = workspaces/<WORKSPACE>`; `mkdir -p <WORKSPACE_DIR>/.repair_history`.
- Write `<WORKSPACE>` to `.current_workspace` at the repo root.
- `python -m web_ui.cli set workspace=<WORKSPACE> status=running`

## Step 0c — decide the trajectory mode

Read `prompts/trajectory_mode_detection.md` (the rule and procedure) first.

**If the workspace already has a mode** (`python -m runtime.mode
<WORKSPACE_DIR> --explain` prints `concrete` or `abstract`) **and** an
`env_config.py`, ask whether to keep the existing setup:

```bash
python -m web_ui.cli ask --prompt "This workspace is already set up. Keep its environment setup, or start over?" \
    --options '[{"label":"Keep it"},{"label":"Start over"}]'
```

On "Keep it", keep the recorded mode and go straight to the hand-off
(the mode file will offer to keep the existing environment). On "Start
over", continue below.

**Ask where the environment and reward live**, as one form:

```bash
python -m web_ui.cli ask --prompt "Tell me about the task whose reward you want to debug." \
    --fields '[
      {"name":"environment","label":"The environment / agent","description":"A gym id (e.g. Hopper-v4), a path to its code, or a description of the task and of what acts in it (e.g. an RL policy, or an LLM agent with tools).","placeholder":"e.g. LunarLander-v3  —  or  /path/to/my_env/  —  or  an LLM coding agent that fixes failing tests"},
      {"name":"reward","label":"The reward function","description":"A path to the file that holds it (Python code, or a written rubric / grading doc), paste it, or describe it in words. Leave blank if you do not have one yet.","placeholder":"e.g. /path/to/reward.py  —  or  /path/to/grading_rubric.md"}
    ]'
```

Then **inspect what they gave you**: read the referenced files/code (the
env's spaces and `step`, where the reward is computed, how actions are
produced). Optionally run the evidence scan:

```bash
python -m runtime.detect_mode_signals <paths the user gave> [--reward <reward path>]
```

Apply the rule: **abstract** if the reward is natural language *or* the
policy is a language model / agentic system; otherwise **concrete**. If it
is genuinely ambiguous, ask the specific missing fact on the website
(e.g. "Are the agent's actions produced by a language model?").

**Confirm with the user**, recommending your decision first, with a
one-sentence plain-language reason tied to what they gave you:

```bash
python -m web_ui.cli ask --prompt "<one sentence: what you found and what you recommend, e.g. 'Your reward is a written grading rubric, so I recommend describing possible runs in text and scoring them against it — nothing needs to be run.'>" \
    --options '[
      {"label":"<recommended option> (recommended)","description":"..."},
      {"label":"<the other option>","description":"..."}
    ]'
```

using the two option names "Run your environment and record real
trajectories" and "Describe trajectories in text (nothing is run)". If the
user overrides a choice the rule says is required (e.g. real trajectories
with a reward that exists only as prose), explain in one sentence what
they would need to provide (a runnable env and a Python reward) and
re-ask once; then respect their answer.

**Record it** (the reasons are internal — cite what you saw):

```bash
python -m runtime.mode <WORKSPACE_DIR> --set <concrete|abstract> \
    --reason "<reason 1>" --reason "<reason 2>"
```

If the workspace previously had files from the *other* mode (e.g. a
`designed_reward_fn.py` and you are now in abstract mode), leave them —
the recorded mode decides which files are used.

## Step 1 — hand off to the mode's setup

```bash
MODE=$(python -m runtime.mode <WORKSPACE_DIR>)
```

- `concrete` → Read `.claude/skills/repair-setup/concrete.md` and follow
  it from "What to do". Also read `modes/concrete.md` (the workspace
  contract).
- `abstract` → Read `.claude/skills/repair-setup/abstract.md` and follow
  it from "What to do". Also read `modes/abstract.md`.

Read **only** the file for this workspace's mode, carry the user's
answers from Step 0c into it (do not ask for the environment or reward
location again), and do not mix instructions from the other mode.
