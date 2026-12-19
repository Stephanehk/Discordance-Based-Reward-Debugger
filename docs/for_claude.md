# Installing the Discordance-Based Reward Debugger (instructions for Claude Code)

You are Claude Code, opened in a user's project directory that contains the
source code of a reinforcement-learning environment or an agentic / LLM
system. The user asked you to install the reward debugging tool for a named
task (e.g. "for task drawer-open"). Follow the steps below in order. Ask the
user to confirm at the marked points; otherwise proceed on your own.

Everything you write goes inside the cloned repo, never into the user's own
source tree. Call the directory you were opened in `PROJECT_DIR` (absolute
path) and the clone `REPO_DIR` = `PROJECT_DIR/Discordance-Based-Reward-Debugger`.

## 1. Clone and install

```bash
git clone https://github.com/Stephanehk/Discordance-Based-Reward-Debugger.git
pip install -r Discordance-Based-Reward-Debugger/requirements.txt
```

Skip the clone if `REPO_DIR` already exists. Use the same Python that runs
the user's environment. If this file is newer in the clone than the copy you
are reading, follow the clone's copy at `REPO_DIR/docs/for_claude.md`.

## 2. Find the environment and decide which kind of trajectories it needs

Read the user's source code and identify the environment for the task the
user named: for a Gym/Gymnasium environment, the class (or registered id),
how to construct it, the observation and action spaces, and the episode
horizon; for an agentic system, what the agent is given, what it can do,
and how its outcome is evaluated. Also find where the reward is defined. If
the name matches nothing, or matches several tasks, ask the user which one
they mean.

Derive the workspace name from the task name (lowercase, underscores), for
example `drawer_open`. Call it `NAME`.

Then decide the **trajectory mode**, following
`REPO_DIR/prompts/trajectory_mode_detection.md`. In short, use
**abstract** (text trajectories) if **either** the reward is written in
natural language (a rubric, grading doc, or LLM-judge prompt) **or** the
policy is a language model / agentic system; otherwise use **concrete**
(real rollouts of a Gym env with a Python reward). For evidence, you can run
`python -m runtime.detect_mode_signals PROJECT_DIR --reward <reward file>`
from `REPO_DIR`. Tell the user which kind you chose and why in one sentence;
if it is genuinely unclear, ask.

- **concrete** → continue with steps 3–5.
- **abstract** → skip steps 3–5 and follow "A. Abstract tasks" below, then
  continue with step 6.

## 3. Find the reward function

Find where the environment computes its per-step reward (usually inside
`step`). Rewrite it as a pure function of a single transition:

```python
def designed_reward_fn(obs, act, next_obs) -> float:
```

It may use only `obs`, `act`, `next_obs`, and constants. If the original
reward reads simulator state that is not in the observation, make
`make_env()` (step 5) wrap the environment and append those quantities to
the end of the observation, then read them from `next_obs` here. Document
any appended dimensions in `OBS_DESCRIPTION`.

**Always ask the user to confirm (1 of 2), and wait for the answer.**
Never assume the reward you found is the one they mean. Show them the
original code you found, where in their codebase it lives, and the
`designed_reward_fn` you wrote from it, then ask: "Is this the reward
function you want debugged?" If the codebase has several candidates, list
them all and ask which one. Do not write any workspace files until the
user has said yes; if they say no, ask them to point you to the right
function or paste it, and show the result back for confirmation again.

## 4. Decide how to visualize trajectories

Pick one, in this order of preference, and **ask the user to confirm
(2 of 2)**:

1. **Video of the real environment**, if the environment can render RGB
   frames (`render_mode="rgb_array"`). Set `CAPTURE_FRAMES = True` in
   `env_config.py` and make `make_env` accept a `render_mode` keyword. The
   `viz.py` then just copies the recorded video:

   ```python
   import os, shutil
   from runtime.trajectory_io import video_path_for

   VIZ_EXT = ".mp4"

   def visualize_trajectory(trajectory, metadata, out_path, source_path=None, **_):
       sidecar = video_path_for(source_path)
       os.makedirs(os.path.dirname(out_path), exist_ok=True)
       shutil.copyfile(sidecar, out_path)
   ```

2. **Plots**, if there is no renderer: `viz.py` draws the trajectory
   itself (for example, time series of the most meaningful observation
   dimensions) and saves a PNG. `VIZ_EXT = ".png"`.

3. **Text only**: omit `viz.py`. Each comparison then shows only the list
   of how the two trajectories differ.

## 5. Write the workspace

Create `REPO_DIR/workspaces/NAME/` with:

- `env_config.py` exposing
  - `make_env(render_mode=None)` returning the environment (add
    `sys.path.insert(0, "PROJECT_DIR")` at the top so the user's code
    imports; use the absolute path),
  - `OBS_DESCRIPTION: str`, a plain-English meaning for every observation
    dimension,
  - `ACTION_DESCRIPTION: str`, a plain-English description of the action
    space,
  - `MAX_EPISODE_STEPS: int`, the horizon,
  - `CAPTURE_FRAMES = True` if you chose video.
- `designed_reward_fn.py` from step 3.
- `viz.py` from step 4 (unless text only).

Then record the mode and write the workspace name to
`REPO_DIR/.current_workspace` (just `NAME`, no newline needed):

```bash
python -m runtime.mode workspaces/NAME --set concrete --reason "<what you saw, e.g. Box obs, Python per-step reward in step()>"
```

Smoke-test from `REPO_DIR`:

```bash
python -c "import sys; sys.path.insert(0, 'workspaces/NAME'); \
from env_config import make_env, MAX_EPISODE_STEPS; from designed_reward_fn import designed_reward_fn; \
e = make_env(); r = e.reset(); obs = r[0] if isinstance(r, tuple) else r; \
a = e.action_space.sample(); s = e.step(a); \
print('reward sample:', designed_reward_fn(obs, a, s[0]), 'horizon:', MAX_EPISODE_STEPS)"
```

If you chose video, also check that `make_env(render_mode="rgb_array").render()`
returns an image array after `reset()`. Fix anything that fails.

## A. Abstract tasks (instead of steps 3–5)

Create `REPO_DIR/workspaces/NAME/` (with empty `__init__.py` files in
`gather_evidence/` and `candidate_performance_metrics/`, and a
`.repair_history/` directory) containing:

- `env_config.py` exposing two plain strings, written for a reader who has
  never seen the task (see `REPO_DIR/modes/abstract.md`):
  - `TASK_DESCRIPTION` — what the agent is given (inputs, tools,
    permissions, budget) and what counts as completing the task well,
  - `AGENT_MONITOR` — how the outcome is evaluated: every check, test,
    judge, or monitor, and what each one examines.
- `reward_rubric.md` — the user's reward as a natural-language scoring
  rubric (scale + every criterion with its weight). Translate it
  **faithfully**; do not fix or improve it. Quote the original (prose,
  judge prompt, or code) verbatim in an HTML comment at the top.

**Always ask the user to confirm (1 of 2), and wait for the answer.** Show
them the original reward you found, where it lives, and the rubric you
wrote from it, and ask: "Is this the reward you want debugged?" Do not
write any workspace files until they say yes.

There is no visualization step: each comparison shows the trajectory texts.
Ask the user to confirm the task description instead **(2 of 2)**: show
`TASK_DESCRIPTION` and `AGENT_MONITOR` and ask whether anything about what
the agent can do, or how it is evaluated, is missing.

Then, from `REPO_DIR`:

```bash
python -m runtime.mode workspaces/NAME --set abstract --reason "<what you saw, e.g. reward is the prose rule in GRADING.md; policy is an LLM agent>"
python -c "import sys; sys.path.insert(0, 'workspaces/NAME'); import env_config as e; assert e.TASK_DESCRIPTION and e.AGENT_MONITOR; print('ok')"
```

and write `NAME` to `REPO_DIR/.current_workspace`.

## 6. Start the tool and keep going in this session

From `REPO_DIR`:

```bash
python -m web_ui.cli launch
python -m web_ui.cli clear
python -m web_ui.cli set workspace=NAME status=awaiting
python -m web_ui.cli post --type markdown --content "The environment and reward function for **NAME** are set up."
```

(`launch` is fine to run when a server is already up; `clear` empties
the page of anything from an earlier session.) Tell the user, in the
terminal, that the tool's page is at **http://127.0.0.1:8000** and that
everything from here on happens there.

Then run the tool yourself, in this same session. Its steps are written
as instruction files in the clone, not as commands you can call from the
user's directory, so read them and carry them out:

1. `cd REPO_DIR` and keep that as your working directory from now on;
   every path in the instruction files is relative to it.
2. Read `CLAUDE.md` and follow its rules for the rest of the session.
3. Read `.claude/skills/repair-init/SKILL.md` and carry it out (it is a
   short router: it reads the workspace's mode and sends you to
   `concrete.md` or `abstract.md` in the same folder).
4. Whenever an instruction file says to invoke another skill (for example
   `Skill(skill="repair-round")`, or `/repair-round`), read that skill's
   `SKILL.md` under `.claude/skills/` and carry it out instead.

Do not run or follow `/repair-setup`; this installation replaced it. Do
not tell the user to open a new Claude Code session.
