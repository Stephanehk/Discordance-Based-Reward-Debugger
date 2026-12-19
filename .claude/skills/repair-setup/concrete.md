
# /repair-setup — concrete mode: runnable environment + Python reward

You are here because the router in `SKILL.md` already (a) launched the web
UI, (b) resolved the workspace, and (c) decided this workspace runs in
**concrete mode** (a runnable Gym/Gymnasium environment and a Python
reward over `(obs, act, next_obs)`) and recorded it in
`workspaces/<WORKSPACE>/workspace.json`. Do not repeat those steps. The
workspace contract for this mode is `modes/concrete.md`; the shared rules
(web UI, tone, chaining) are in `CLAUDE.md`.

`WORKSPACE_DIR = workspaces/<WORKSPACE>`. Make sure the scaffolding exists:
`mkdir -p <WORKSPACE_DIR>/gather_evidence <WORKSPACE_DIR>/candidate_performance_metrics`
and create an empty `__init__.py` in each of those two subdirectories.

## Tone for messages to the user

Treat the user as someone who will never read the codebase. Don't
mention internal file names, directory structure, or boilerplate scripts
in anything you post to the website. Talk in terms of **outcomes** —
"set up the environment", "identify flaws in your reward function" —
not implementation. Save file paths for tool calls.

**Never call any behavior, reward, or trajectory "correct" or
"incorrect."** At most, frame things as *possibly* correct/incorrect or
"appears aligned/misaligned with what you described." Whether something
is actually right is the user's call — the system surfaces evidence,
not verdicts. (See `CLAUDE.md` for the full tone rules.)

## Web UI is the only user-facing channel

Every message the user reads goes to the web UI via `python -m
web_ui.cli post`. Every question goes via `python -m web_ui.cli ask`,
and the agent reads the answer from the CLI's stdout. **Do not** call
the `AskUserQuestion` tool here. See `CLAUDE.md` → "Web UI — the
user-facing channel" for the full reference.

## Reuse what the mode-detection step learned

The router asked the user where their environment and reward live and
inspected them. **Reuse those answers — do not ask again.** If the user
already named a gym id or `module:ClassName`, or pointed at the env's
source, use it in Step 1 without re-asking. If they pointed at an
existing Python reward, offer it in Step 2 (see "If the user already has
a Python reward" below).

## What to do

### Step 1 — identify the environment

Ask the user **which gym environment** they want to use. Accept either:
- a gymnasium / gym id like `"Hopper-v4"` or `"CartPole-v1"`, or
- a path to a custom env class (`module:ClassName`).

If `<WORKSPACE_DIR>/env_config.py` already exists, confirm via the web UI
before overwriting — the user may have hand-crafted it:

```bash
python -m web_ui.cli ask --prompt "An environment is already set up for this workspace. Keep it, or replace it?" \
    --options '[{"label":"Keep the existing one"},{"label":"Replace it"}]'
```

If env_config.py is missing or being replaced and the detection step did
not already identify the environment, ask for the env id / class via:

```bash
python -m web_ui.cli ask --prompt "Which environment do you want to use? (e.g. a gym id like 'Hopper-v4', or a 'module:ClassName' path.)" --input text
```

…then write `<WORKSPACE_DIR>/env_config.py` so it exports:
- `make_env()` — returns the env. Use `gymnasium.make(...)` for ids, or
  import-and-instantiate for custom classes.
- `OBS_DESCRIPTION` — multi-line string describing each observation
  dimension. Use the env's documentation; if unclear, instantiate the env
  once and inspect `env.observation_space`.
- `ACTION_DESCRIPTION` — same for the action space (discrete values or
  per-dim meaning for Box).
- `MAX_EPISODE_STEPS` — int; use `env.spec.max_episode_steps` if present,
  else a reasonable cap (default 1000 if you really can't infer one).

If the env requires a non-default pip install, also write
`<WORKSPACE_DIR>/requirements.txt` listing those packages.

Verify it imports cleanly (activating the workspace's conda env first
if it declares one — see "Per-workspace conda env" in `modes/concrete.md`):

```bash
ENV=$(cat workspaces/<WORKSPACE>/.conda_env 2>/dev/null); if [ -n "$ENV" ]; then source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$ENV"; fi; \
python -c "import sys; sys.path.insert(0, 'workspaces/<WORKSPACE>'); \
from env_config import make_env; e = make_env(); \
print(e.observation_space, e.action_space)"
```

Post a one-line status update saying the environment is set up — do not
list file names:

```bash
python -m web_ui.cli post --type status --content "The environment is set up."
```

### Step 2 — get the reward function (Python only, for now)

This is the **first reward decision in every session** — always elicit
the reward from the user. Do **not** assume a pre-existing
`designed_reward_fn.py` as a default to show back; if one already
exists in the workspace (e.g. a leftover from a prior session), it is
overwritten by whatever the user submits here. The tool currently takes
only a Python implementation of the reward, not a description of one.

#### If the user already has a Python reward

If the detection step found an existing Python reward (a file the user
pointed at, or the env's own per-step reward inside `step`), rewrite it
as a pure function `designed_reward_fn(obs, act, next_obs) -> float`
(only `obs`, `act`, `next_obs` and constants; if it reads simulator state
missing from the observation, make `make_env()` append those quantities
to the observation and document them in `OBS_DESCRIPTION`). Post the
original code and your port as code messages and ask:

```bash
python -m web_ui.cli ask --prompt "Is this the reward function you want debugged?" \
    --options '[{"label":"Yes, use it"},{"label":"No — I will write it myself"}]'
```

On "Yes", write it to `<WORKSPACE_DIR>/designed_reward_fn.py` and skip
the stub below (still run Step 3, then go to Step 4). On "No", continue
with the stub.

#### Otherwise — leave a stub

Write a stub `<WORKSPACE_DIR>/designed_reward_fn.py`:

```python
"""Designed reward for <env id>.

<paste env summary: obs dims with meanings, action space>

Fill in the body. Signature must be unchanged.
"""

def designed_reward_fn(obs, act, next_obs) -> float:
    raise NotImplementedError("Fill in designed_reward_fn before running /repair-init.")
```

Tell the user where to write the reward (this is the one place a file
path is named):

```bash
python -m web_ui.cli post --type markdown --content "A stub reward function is in place. Fill in its body in \`workspaces/<WORKSPACE>/designed_reward_fn.py\`, then press the button below."
```

### Step 3 — sanity check

Smoke-test the reward (the result is for the agent only — do **not**
post the raw output to the website):

```bash
ENV=$(cat workspaces/<WORKSPACE>/.conda_env 2>/dev/null); if [ -n "$ENV" ]; then source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$ENV"; fi; \
python -c "import sys; sys.path.insert(0, 'workspaces/<WORKSPACE>'); \
from env_config import make_env; from designed_reward_fn import designed_reward_fn; \
import numpy as np; e = make_env(); \
obs = e.reset()[0] if isinstance(e.reset(), tuple) else e.reset(); \
a = e.action_space.sample(); \
step = e.step(a); next_obs = step[0]; \
print('reward sample:', designed_reward_fn(obs, a, next_obs))"
```

If the stub body was left unfilled, `NotImplementedError` is expected — that's fine.

### Step 4 — wait for the reward to be written, then chain to /repair-init

If the user already confirmed an existing reward in Step 2, there is
nothing left for them to do: post a one-line status ("The environment
and reward function are set up.") and invoke `Skill(skill="repair-init")`
directly, with no button. Otherwise use the button below.

The button here is the user's signal that the reward file is written;
it is the only button in the setup flow. When the user clicks it, the
agent invokes the next skill directly via the `Skill` tool.

```bash
ANSWER=$(python -m web_ui.cli cta \
    --prompt "The environment is set up. Press when your reward function is written." \
    --label  "Identify possible flaws" \
    --value  "repair-init")
NEXT=$(printf %s "$ANSWER" | python -c "import json,sys;print(json.load(sys.stdin)['value'])")
```

`cta` blocks until the user clicks. Once it returns, invoke the next
skill in the same agent turn:

```
Skill(skill="$NEXT")     # i.e. Skill tool with skill="repair-init"
```

Do not finish the skill turn without either (a) posting a CTA that
advances to the next step or (b) handing off via the Skill tool.
