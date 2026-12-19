# Abstract mode — text task spec, natural-language reward, text trajectories

A workspace is in **abstract mode** when `python -m runtime.mode
workspaces/<name>` prints `abstract` (see `CLAUDE.md` → "Trajectory
modes"). This is the mode for tasks where the reward is written in natural
language (a rubric, grading doc, LLM-judge prompt) **or** the policy is a
language model / agentic system. There is no environment to step and no
policy code to run: trajectories are **abstract trajectories** — short
text descriptions of plausible runs — and Claude is the engine. Claude:

1. **rolls out** a text policy description into an abstract trajectory,
2. **judges** each trajectory against the reward rubric to a score,
3. **rates** each trajectory's characteristics and alternative-perspective
   scores,

and writes all of it to disk. The deterministic scripts
(`select_pairs.py`, `find_informative_pairs.py`) only read those on-disk
scores to dump the table, render comparisons (with the trajectory texts in
the web-UI cards), snapshot, and verify.

The skill files for this mode are `.claude/skills/<skill>/abstract.md`;
the frozen prompts are under `prompts/abstract/`. Everything in
`CLAUDE.md` (the web UI as the only channel, tone, chaining, reward
introspection, End session) applies unchanged — abstract sessions look the
same to the user as concrete ones, with text in place of videos.

Reward hash for the decomposition stamp and the reward sidecars: sha1 of
`workspaces/<name>/reward_rubric.md`, first 12 hex chars, prefixed
`sha1:` — `runtime.abstract_io.rubric_hash(path)`.

## Workspace layout

```
workspaces/<name>/
├── workspace.json                      # {"mode": "abstract", "reasons": [...]}
├── env_config.py                       # the TASK SPEC (authored in /repair-setup)
├── reward_rubric.md                    # the designed reward, in words (authored in /repair-setup)
├── gather_evidence/
│   ├── trajectory_features.py              # characteristics (authored in /repair-init)
│   ├── data_collection_policy_round_1.py   # text policies (authored in /repair-round)
│   ├── round_{k}_trajectories/             # abstract trajectory json, one per rollout
│   ├── round_{k}_trajectory_features/      # characteristics + perspective scores json
│   └── round_{k}_trajectory_rewards/       # reward-rubric scores json
├── candidate_performance_metrics/
│   └── performance_metrics.py              # perspective declarations (authored in /repair-init)
└── .repair_history/                         # decomposition, tables, selections, snapshots, _ui_payload
```

## Generating and scoring trajectories

There are no batch scripts for rollout or scoring — Claude does this work
directly and writes the results in exactly these formats (paths are
workspace-relative; use `runtime.abstract_io`).

### Rolling out a text policy into an abstract trajectory

For each policy in a round and each of its samples, read
`prompts/abstract/abstract_rollout_prompt.md`, the task spec, and the
policy description, then write one plausible abstract trajectory in the
prompt's disciplined form (a short bold plain-English account of what the
agent does and how it comes out, optionally an italic detail line; every
trajectory identifiable from a single run). Vary the samples — different
plausible ways that policy could play out. Save with
`runtime.abstract_io.save_trajectory(path, trajectory_text, metadata, policy_description)`:

```
gather_evidence/round_{k}_trajectories/{policy_slug}__traj_{i:03d}.json
  { "trajectory_text": "...", "policy_description": "...",
    "metadata": {"round": k, "policy": "<policy_slug>",
                 "rollout_index": i, "seed": <int>} }
```

### Scoring

Two sidecars per trajectory (`runtime.abstract_io.features_path_for` /
`rewards_path_for`):

**Characteristics + perspectives (objective — stable across reward edits):**
```
gather_evidence/round_{k}_trajectory_features/{same_basename}.json
  { "features": [<float>, ...],              # one per declared characteristic, in order
    "names": [[short, desc], ...],           # copied from Trajectory2Features.feature_names
    "metric_values": { "performance_metric_x": <float>, ... },
    "source": "<trajectory json path>" }
```
Rate each characteristic per its `feature_rubric`; score each perspective
per its one-line docstring (higher = better by that perspective).

**Reward (rubric-dependent — regenerated whenever the rubric changes):**
```
gather_evidence/round_{k}_trajectory_rewards/{same_basename}.json
  { "designed_reward": <float>, "rubric_hash": "sha1:..." }
```
Judge the trajectory against `reward_rubric.md`; score as the **average of
a few independent reads**, keep the scale consistent across trajectories
(anchor to the rubric, not to the first trajectories you saw), and stamp
the current rubric hash so staleness is detectable.

`find_informative_pairs.load_records` reads all three files and **skips any
trajectory not yet fully scored** — score every trajectory in a round
before selecting comparisons.

## Invariants (do not break)

**`env_config.py`** exposes the task spec as plain strings:
- `TASK_DESCRIPTION: str` — what the agent is given at the start (inputs,
  tools, permissions, budget) and what counts as completing the task well.
- `AGENT_MONITOR: str` (older workspaces: `EVAL_DESCRIPTION`) — how the
  outcome is evaluated: every independent check / oracle / judge /
  monitor and what each examines.
(No `make_env`, obs/action description, or horizon.)

**`reward_rubric.md`** — the designed reward as a natural-language rubric:
the scoring scale and every criterion with its relative weight. This is
what Claude judges each trajectory against and what the user edits to
repair the reward.

**`gather_evidence/trajectory_features.py`** exposes `class
Trajectory2Features` with:
- `feature_names: list[tuple[str, str]]` — `(short_name, description)`;
  `description` is what the user sees per characteristic.
- `feature_rubric` — one line per characteristic: exactly how to rate it
  from the text (scale, what counts as high vs. low).
- optionally `feature_units: list[str]`.
(No `get_traj_features` — the module is read, not executed.)

**`candidate_performance_metrics/performance_metrics.py`** — one or more
`performance_metric_*` **declaration stubs** (never called); each one-line
docstring is the perspective description (under the hood only).

**`gather_evidence/data_collection_policy_round_{k}.py`** — a module-level
`POLICIES: list[dict]`, each `{"slug", "hypothesis" (an `H#` or
"reward-maximizer"), "description" (the text policy)}`. Each round includes
a policy that maximizes the current rubric and at least one targeting a
still-untested exploit hypothesis.

**Rollout budget per round:** a handful of policies, ~1–5 samples each,
**≤ ~30 trajectories per round** (Claude writes and scores each inline).

## When the user iterates

- **Edits `reward_rubric.md`:** the trajectory texts, characteristics, and
  perspective scores stay; re-judge the reward sidecars (stale
  `rubric_hash`) and re-run `/repair-preferences` or `/repair-verify`.
- **Wants new evidence:** `/repair-round` adds a round whose policies see
  the current rubric and all prior rounds.
- **Wants a new characteristic:** add it to `trajectory_features.py` and
  rate it on every existing trajectory (append to each features sidecar's
  `features`/`names`).

## Conventions for authored Python

- Plain data declarations over logic — workspace modules are read, not
  executed, for scoring.
- Per-characteristic and per-perspective one-line docstrings/rubric lines
  are required.

## How to run the scripts (abstract mode)

Any Python 3.10+ with `numpy`; no per-workspace conda env is needed.

```
python select_pairs.py --workspace workspaces/<name> --mode dump
python select_pairs.py --workspace workspaces/<name> --mode render \
       --selection workspaces/<name>/.repair_history/_selection.json
python find_informative_pairs.py --workspace workspaces/<name> --check-snapshots
```
