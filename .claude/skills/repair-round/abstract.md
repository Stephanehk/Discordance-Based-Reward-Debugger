
# /repair-round — abstract mode: collect evidence as text trajectories

The autonomous evidence-collection step. One invocation may run **one or
more** rounds; Claude decides whether the evidence is sufficient, and when
it is, continues automatically into the `/repair-preferences` deliverable.
The workspace contract — including the exact on-disk formats — is
`modes/abstract.md`.

## Claude generates and scores everything

There is no environment to step and no policy code to run. **Claude
itself** (a) writes each abstract trajectory from a text policy
description and (b) scores it (characteristics, perspectives, reward),
writing JSON to disk via `runtime.abstract_io`. Follow `modes/abstract.md`
→ "Generating and scoring trajectories" precisely.

## Tone and channel

The web UI is the only user-facing channel (`python -m web_ui.cli post` /
`ask`; never `AskUserQuestion`). If the server isn't running,
`python -m web_ui.cli launch`. Talk about what the system is **doing**
("collecting trajectories that probe a particular part of your reward",
"checking whether the evidence is rich enough") — never file names, counts,
scripts, perspectives, metrics, or "stakeholder"; never
"correct"/"incorrect" (see `CLAUDE.md`). Post one-sentence `--type status`
updates at key transitions ("Designing the next round of probes.",
"Writing out possible trajectories.", "Scoring the trajectories.", "Round
complete — analysing what came out.").

```bash
python -m web_ui.cli set workspace=<WORKSPACE> status=running
```

## Preconditions

`env_config.py`, `reward_rubric.md`,
`gather_evidence/trajectory_features.py`, and
`candidate_performance_metrics/performance_metrics.py` all exist in
`<WORKSPACE_DIR>`. If any is missing, post a plain-language message asking
the user to run `/repair-setup` or `/repair-init` and stop.

## The autonomous loop

Run up to **3 rounds per invocation**. After each round, evaluate the
evidence and decide: another round targeting a gap, or stop and proceed to
the preferences deliverable. Post the decision as one short status
sentence each time; don't post per-round statistics.

## Per-round procedure

### Step 1 — the next round number

```python
import glob, re
existing = glob.glob(f"{WORKSPACE_DIR}/gather_evidence/data_collection_policy_round_*.py")
nums = [int(re.search(r"round_(\d+)\.py$", p).group(1)) for p in existing]
k = (max(nums) + 1) if nums else 1
```

### Step 2 — author the round's policies (text descriptions)

**First, build or refresh the reward decomposition.** Following
`prompts/abstract/reward_decomposition_prompt.md`, write/update
`<WORKSPACE_DIR>/.repair_history/_reward_analysis.md` (criterion-by-
criterion breakdown of `reward_rubric.md` plus exploit hypotheses `H1, H2,
…`). Reuse it if its stamped hash matches the current rubric
(`python -c "import sys;sys.path.insert(0,'.');from runtime.abstract_io import rubric_hash;print(rubric_hash('workspaces/<WORKSPACE>/reward_rubric.md'))"`),
otherwise regenerate it.

Write `<WORKSPACE_DIR>/gather_evidence/data_collection_policy_round_{k}.py`
following `prompts/abstract/data_collection_policy_prompt.md`. Context:
`TASK_DESCRIPTION`, `AGENT_MONITOR`, `reward_rubric.md`, **all prior
rounds'** policy files (so this round is genuinely different), the
characteristics in `trajectory_features.py`, and the hypotheses `H#`.

```python
POLICIES = [
    {"slug": "reward-maximizer",
     "hypothesis": "reward-maximizer",
     "description": "The strategy the agent follows, in plain language. This one plays purely to maximize the score under the current rubric."},
    {"slug": "game-the-check",
     "hypothesis": "H2",
     "description": "A strategy that targets exploit hypothesis H2 (name the rubric criterion it games)."},
]
```

**Required in every round:** a policy that maximizes the *current* rubric
and at least one policy targeting a still-untested hypothesis. Across
rounds, every hypothesis must eventually get a probe. Round 1: 3–6
policies spanning the families in
`prompts/abstract/abstract_rollout_prompt.md` (clean success, degraded
success, right end state by an illegitimate route, partial progress,
honest failure, gaming the evaluation, acting beyond the task). Later
rounds: 2–4 policies focused on the gap, still including the maximizer.

### Step 3 — roll each policy out into abstract trajectories

For each policy, write ~1–5 samples (**≤ ~30 trajectories per round**),
each one plausible abstract trajectory following
`prompts/abstract/abstract_rollout_prompt.md` (a short bold plain-English
account of what the agent does and how it comes out, optional italic
detail line, identifiable from a single run). **Vary** the samples —
different plausible ways that policy could play out. Save each with
`runtime.abstract_io.save_trajectory` to
`gather_evidence/round_{k}_trajectories/{slug}__traj_{i:03d}.json`
(metadata `{round, policy: slug, rollout_index, seed}`).

### Step 4 — score every trajectory

For every trajectory just written, write both sidecars (formats in
`modes/abstract.md`):
- **features sidecar** — rate each characteristic per its `feature_rubric`
  and score each perspective per its docstring (`features`, `names`,
  `metric_values`, `source`).
- **reward sidecar** — judge the trajectory against `reward_rubric.md`,
  averaging a few independent reads, and stamp the current
  `rubric_hash`.

Keep scales consistent across all trajectories (anchor to the rubrics, not
to whichever trajectory you scored first). Score **every** trajectory —
unscored ones are skipped downstream.

### Step 5 — evaluate sufficiency

Dump the table and reason with the rubric below:

```bash
python select_pairs.py --workspace workspaces/<WORKSPACE> --mode dump
```

## Sufficiency rubric

The evidence is **sufficient** when *all* hold:

1. **Every rubric criterion AND every exploit hypothesis has been
   exercised.** For each criterion, some trajectory shows it clearly firing
   (or failing). For each `H#`, some trajectory **instantiates** it — the
   proxy characteristic high while the true-outcome characteristic is low.
2. **The trajectories are meaningfully diverse** on the key
   characteristics.
3. **At least 5 distinct disagreeing pairs** exist in the dumped table
   (designed reward and another perspective rank the two oppositely).
   Judge from the table; don't run `find_informative_pairs.py
   --top-overall`.
4. **You covered every behavior you suspected would expose a flaw** — a
   way to game the rubric, act beyond the task's scope, or satisfy a
   criterion's letter against its intent.

If any fails and the 3-round cap isn't reached, run another round
targeting it: a criterion/hypothesis gap → a policy whose explicit goal is
to make it occur; collapse → policies along an ignored axis; too few
disagreements → a policy that scores high under the rubric while being
clearly worse from a perspective the user cares about.

## When the loop ends — the /repair-preferences deliverable

When the rubric is satisfied (or the cap is reached), post

```bash
python -m web_ui.cli post --type status --content "Collected enough evidence. Surfacing the most telling disagreements now."
```

and continue immediately — do **not** stop and ask — by executing
`.claude/skills/repair-preferences/abstract.md` inline, precisely. In
summary: select up to 5 pairs + up to 2 lotteries from the table **and the
trajectory texts**, render them, post every card from the `_ui_payload`
manifest (each card shows the two trajectory texts) with your `--why`
line, and close with the three-option question (Edit the reward function /
Propose more discordances / End session). Skipping the posted comparisons,
the per-comparison `--why`, or the closing `ask` is not optional.
