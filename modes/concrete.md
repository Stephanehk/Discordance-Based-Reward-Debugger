# Concrete mode — runnable environment, Python reward, real rollouts

A workspace is in **concrete mode** when `python -m runtime.mode
workspaces/<name>` prints `concrete` (see `CLAUDE.md` → "Trajectory
modes"): the environment is a runnable Gym/Gymnasium env, the reward is a
Python function `designed_reward_fn(obs, act, next_obs) -> float`, and
trajectories are real rollouts of `(obs, act, next_obs)`. The skill files
for this mode are `.claude/skills/<skill>/concrete.md`. Everything in
`CLAUDE.md` (web UI, tone, chaining, reward introspection) also applies.

Reward hash for the decomposition stamp: sha1 of
`workspaces/<name>/designed_reward_fn.py` (see
`prompts/reward_decomposition_prompt.md`). Prompts for this mode live
directly under `prompts/`.

## Workspace layout

```
└── workspaces/
    └── <name>/                          # one directory per env (e.g. hopper)
        ├── env_config.py               # authored in /repair-setup
        ├── designed_reward_fn.py       # authored or stubbed in /repair-setup
        ├── viz.py                      # optional: trajectory visualization hook
        ├── requirements.txt            # optional, env-specific deps
        │
        ├── gather_evidence/
        │   ├── trajectory_features.py             # authored in /repair-init
        │   ├── data_collection_policy_round_1.py  # authored in /repair-round
        │   ├── data_collection_policy_round_2.py
        │   ├── ...
        │   ├── round_{k}_trajectories/            # pickle files, one per rollout
        │   └── round_{k}_trajectory_features/     # json files, one per rollout
        │
        ├── candidate_performance_metrics/
        │   └── performance_metrics.py             # authored in /repair-init
        │
        └── viz/                                    # written by /repair-preferences
            └── round{i}/{pair,lottery}{j}/        # per-comparison visualizations
```

## Invariants (do not break)

These contracts are what makes `runtime/` and `find_informative_pairs.py`
workspace-agnostic. Every authored file inside a workspace must conform.
Paths below are relative to the workspace root unless noted.

**`env_config.py`** exposes:
- `make_env()` → a gym/gymnasium-compatible env (reset/step). Wraps either
  `gym.make(...)` or a custom class.
- `OBS_DESCRIPTION: str` — human-readable per-dimension obs description.
- `ACTION_DESCRIPTION: str` — human-readable action-space description.
- `MAX_EPISODE_STEPS: int` — episode horizon used by rollout (default 1000
  if you can't infer one).

**`designed_reward_fn.py`** exposes:
- `designed_reward_fn(obs, act, next_obs) -> float`.

**`gather_evidence/trajectory_features.py`** exposes:
- `class Trajectory2Features` with:
  - `feature_names: list[tuple[str, str]]` — `(short_name, description)` per feature, declared on the class.
  - `get_traj_features(self, trajectory) -> list[float]` — trajectory is `[(obs, act, next_obs), ...]`.
  - `pretty_print_features(self, features) -> None` — uses `feature_names` for labels.

**`gather_evidence/data_collection_policy_round_{k}.py`** exposes:
- One or more classes whose names start with `DataCollectionPolicy`. Each:
  - `__init__(self, env)` — receives the env so it can read action/obs space.
  - `act(self, obs) -> action` — returns an action valid for `env.action_space`.
- Optionally a module-level `POLICIES = [Cls1, Cls2, ...]` list (preferred);
  if absent, `run_round.py` discovers classes by name prefix.

**`candidate_performance_metrics/performance_metrics.py`** exposes:
- One or more functions whose names start with `performance_metric_`. Each:
  - Signature `(traj) -> float`, where `traj = [(obs, act, next_obs), ...]`.
  - Docstring is the **perspective description** — used under the hood to
    reason about disagreements; never shown to the user. Keep it one line.

**`viz.py`** (optional — `/repair-preferences` skips visualization if absent):
- `VIZ_EXT: str` — the file extension produced (e.g. `".png"`, `".mp4"`).
- `visualize_trajectory(trajectory, metadata, out_path, source_path=None,
  **_) -> None` — save a visualization for one trajectory to `out_path`
  (already includes `VIZ_EXT`). `trajectory` is the same `[(obs, act,
  next_obs), ...]` list that lives on disk; `metadata` is the dict stored
  alongside it (may contain `seed`, `policy_class`, etc.); `source_path`
  is the trajectory's `.pkl` path on disk — viz hooks that read sidecar
  files (e.g. captured-frame videos) use this to locate them. Take
  `**_` so future kwargs can be added without breakage. Implementations
  should be workspace-appropriate (e.g. a per-feature time-series plot
  for an observation-rich env, a captured-frame mp4 for an env with a
  renderer).

**Per-step frame capture (optional, opt-in):**
- A workspace can declare `CAPTURE_FRAMES = True` in `env_config.py` to
  ask the rollout runners to record one `env.render()` frame per step
  and write an mp4 sibling to the trajectory pickle:
  `gather_evidence/round_{k}_trajectory_videos/{same_basename}.mp4`.
  When set, `make_env` must accept a `render_mode` kwarg (the runners
  pass `render_mode="rgb_array"`). The video contains the actual rolled-
  out frames — no after-the-fact replay — so a workspace `viz.py` can
  surface it by simply locating the sidecar via
  `runtime.trajectory_io.video_path_for(traj.pkl)` and copying it to
  `out_path`.

**Trajectory on disk (workspace-relative):**
- File: `gather_evidence/round_{k}_trajectories/{policy_class}__traj_{i}.pkl`
- Payload: `{"trajectory": [(obs, act, next_obs), ...], "metadata": {...}}`.

**Features on disk (workspace-relative):**
- File: `gather_evidence/round_{k}_trajectory_features/{same_basename}.json`
- Payload: `{"features": [...], "names": [[short, desc], ...], "source": "..."}`.

**Rollout budget per round:**
- A single round writes **at most 100 trajectories total**. The
  `runtime.run_round` / `runtime.run_round_parallel` CLIs clamp
  `rollouts/policy` so `n_policies * rollouts_per_policy ≤ 100`. When
  authoring a round's policies, account for this cap (e.g. with 5
  policies each gets ≤ 20 rollouts).

## When the user iterates

- **Edits `workspaces/<name>/designed_reward_fn.py`:** just rerun
  `/repair-preferences` (or `/repair-verify` to recheck previously
  snapshotted pairs). No new rollouts needed; reward totals are
  recomputed from saved trajectories.
- **Wants new evidence after editing the reward:** run `/repair-round` to
  add another round; policies in round k+1 see the *current* reward and
  prior rounds' policies, so they target the latest reward's flaws.
- **Wants to update features or metrics:** ask, then rewrite the relevant
  file under the workspace in place; re-run `/repair-preferences` (and
  re-run `runtime/compute_features.py` over existing rounds if features
  changed).

## Conventions for authored Python

- Imports at top, no `if __name__` blocks unless the file is a CLI script.
- Use `numpy` freely.
- Prefer plain functions/methods over deep class hierarchies.
- Per-feature/per-metric one-line docstrings are required (they are what
  the user sees during pair pretty-printing).
- Do not write trajectories or features yourself — call into `runtime/`.

## How to run the Python boilerplate (concrete mode)

Python in this repo runs under whatever interpreter the user installed
the requirements into — by default, the `python` on the path.

### Per-workspace conda env (optional)

A workspace that needs its own packages can declare a conda env in a
one-line marker file, `workspaces/<name>/.conda_env` (its contents are
the env name). Before running `runtime.run_round`,
`runtime.run_round_parallel`, `select_pairs.py`,
`find_informative_pairs.py`, or any env smoke test **for a given
workspace**, activate that env if the marker exists; otherwise use the
current Python. The `/repair-*` skills already prepend this to their
commands:

```
ENV=$(cat workspaces/<name>/.conda_env 2>/dev/null)
if [ -n "$ENV" ]; then source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$ENV"; fi
```

The `web_ui.cli` commands work under any env, so posting to the web UI
does not require switching. Only the env-touching boilerplate above
needs the workspace's env.

```
# from the repo root, with `llm` active:
python -m runtime.run_round --workspace workspaces/<name> --round K

# Claude-driven pair selection (the /repair-preferences step):
python select_pairs.py --workspace workspaces/<name> --mode dump
python select_pairs.py --workspace workspaces/<name> --mode render \
       --selection workspaces/<name>/.repair_history/_selection.json

# legacy algorithmic selector (reference + /repair-verify snapshot check):
python find_informative_pairs.py --workspace workspaces/<name> --top-overall 5 --margin 0.05
```

If `.current_workspace` is set, `--workspace` may be omitted.
