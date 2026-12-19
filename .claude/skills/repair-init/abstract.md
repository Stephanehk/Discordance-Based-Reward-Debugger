
# /repair-init — abstract mode: characteristics + perspectives

This skill runs **once** after `/repair-setup`. It declares the trajectory
**characteristics** (how each abstract trajectory is summarised for the
user) and the alternative-perspective **perspectives** used under the hood
to detect reward misspecification. The workspace contract is
`modes/abstract.md`.

## Tone and channel

The web UI is the only user-facing channel (`python -m web_ui.cli post` /
`ask`; never `AskUserQuestion`; no terminal narration). If the server
isn't running, `python -m web_ui.cli launch` first. Talk in outcomes ("set
up the trajectory characteristics", "identify other perspectives"); never
file names, never "stakeholder", never "correct"/"incorrect" (see
`CLAUDE.md`).

```bash
python -m web_ui.cli set workspace=<WORKSPACE> status=running
```

## Preconditions

- `<WORKSPACE_DIR>/env_config.py` exposes `TASK_DESCRIPTION` and
  `AGENT_MONITOR`.
- `<WORKSPACE_DIR>/reward_rubric.md` exists and is filled in (not the
  write-it-yourself stub).

If either is missing or unfilled, post a message asking the user to run
`/repair-setup` first and stop.

## Before authoring — don't overwrite existing work

If `<WORKSPACE_DIR>/gather_evidence/trajectory_features.py` or
`<WORKSPACE_DIR>/candidate_performance_metrics/performance_metrics.py`
already exists, ask per file on the website ("You already have trajectory
characteristics set up — keep them, or replace them?", options "Keep" /
"Replace"). Keep → skip that file; Replace → author it fresh.

## Step 1 — read the reward rubric before authoring

Characteristic authoring is **reward aware**: read `reward_rubric.md` and
enumerate the criteria it scores. The characteristics must let the user
see how each criterion changes and, critically, must separate the **proxy**
a criterion reads (e.g. "the tests pass", "the fill sensor reads full")
from the **true outcome** it stands in for (the bug is actually fixed, the
cup is actually full), so gaming the rubric becomes visible. The verbatim
requirement is in `prompts/abstract/trajectory_features_prompt.md`.

This stage does **not** write the reward decomposition
(`_reward_analysis.md`); `/repair-round` and `/repair-preferences` do.

## Step 2 — write `<WORKSPACE_DIR>/gather_evidence/trajectory_features.py`

Read `prompts/abstract/trajectory_features_prompt.md` for the task text.
Context: `env_config.TASK_DESCRIPTION`, `AGENT_MONITOR`, `reward_rubric.md`.
Conform to `modes/abstract.md` → Invariants:
- `class Trajectory2Features` declaring `feature_names: list[tuple[str,
  str]]` — `(short_name, description)`; `description` is what the user sees.
- `feature_rubric` — one line per characteristic: the scale and what
  counts as high vs. low, so Claude rates it consistently from text.
- optionally `feature_units: list[str]`.
- **No** `get_traj_features` — the module is read, not executed.

Verify (for yourself only):

```bash
python -c "import sys; sys.path.insert(0, 'workspaces/<WORKSPACE>'); \
from gather_evidence.trajectory_features import Trajectory2Features as T; \
assert len(T.feature_names) >= 3; print(len(T.feature_names), 'characteristics OK')"
```

## Step 3 — write `<WORKSPACE_DIR>/candidate_performance_metrics/performance_metrics.py`

Read `prompts/abstract/performance_metrics_prompt.md`. Conform to the
invariants: module-level `performance_metric_*` **declaration stubs** (never
called; body may `raise NotImplementedError`), each with a **one-line
docstring** describing the perspective (used under the hood only). Pick
3–6 genuinely different perspectives — in this setting, perspectives that
reward honest measurement (no gaming the evaluation) and staying within
the task's scope are usually worth including alongside task-quality and
safety perspectives.

```bash
python -c "import sys; sys.path.insert(0, 'workspaces/<WORKSPACE>'); \
import candidate_performance_metrics.performance_metrics as m; \
print([n for n in dir(m) if n.startswith('performance_metric_')])"
```

## Step 4 — confirm and chain into /repair-round

```bash
python -m web_ui.cli post --type status --content "The trajectory characteristics and other perspectives are in place."
```

Nothing is needed from the user, so post no button: call
`Skill(skill="repair-round")` in the same turn. Do not describe which
files were authored.
