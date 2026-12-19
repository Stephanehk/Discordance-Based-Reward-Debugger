
# /repair-preferences — abstract mode: show disagreements on the web UI

## ⚠ CORE CONTRACT (do not skip)

**Every comparison the render returns — up to 5 PAIR cards and up to 2
LOTTERY cards — MUST be posted to the web UI via `python -m web_ui.cli
post --type comparison`, each with its own `--why` line.** The cards show
the trajectory **texts** (already wired into the render's payload), so the
user sees the same comparison cards as in a video-based session, with text
in place of the videos. Post **only** the comparisons — no characteristic
key, summary, or misalignment orientation. Then **always** close with the
three-option `ask` (Edit the reward function / Propose more discordances /
End session).

## Tone and channel

The web UI is the only user-facing channel (`post` / `ask`; never
`AskUserQuestion`). If the server isn't running, `python -m web_ui.cli
launch`. No file names, ids, round numbers, or policy names; never mention
a perspective, metric, or "stakeholder"; never "correct"/"incorrect" (see
`CLAUDE.md`). Post one-sentence status updates ("Analysing the collected
trajectories.", "Selecting the most informative comparisons.").

```bash
python -m web_ui.cli set workspace=<WORKSPACE> status=running
```

## Preconditions

At least one round of scored evidence exists. If none, post a message
asking the user to run `/repair-round` first and stop.

## Procedure

### 1. Select the comparisons — you choose them, not an algorithm

**Informativeness is judged against the reward rubric and its suspected
flaws.** Read `<WORKSPACE_DIR>/reward_rubric.md` and
`<WORKSPACE_DIR>/.repair_history/_reward_analysis.md` (criteria and
exploit hypotheses `H#`). Comparisons you can tie to a criterion or
hypothesis — the reward prefers A because a criterion fired on a proxy
while B actually achieves the underlying outcome — outrank generic
disagreements.

**1a-pre. Refresh the decomposition and re-judge if stale.** If the
rubric's current hash (`runtime.abstract_io.rubric_hash`) differs from the
decomposition's stamp, regenerate `_reward_analysis.md` per
`prompts/abstract/reward_decomposition_prompt.md`, **and re-judge every
reward sidecar whose `rubric_hash` is stale** under the current
`reward_rubric.md` (`modes/abstract.md` → "Scoring"). All of this stays
internal.

**1a. Dump the table.**

```bash
python select_pairs.py --workspace workspaces/<WORKSPACE> --mode dump
```

Writes `.repair_history/_trajectory_table.txt` (id `T001…`, designed-reward
score, every perspective score, every characteristic) and
`_pair_pool.json` (id → trajectory path).

**1b. Read the table AND the trajectory texts** (at the paths in
`_pair_pool.json`) — the texts are what let you reason about what
happened.

- **Pairs:** head-to-head comparisons where the designed reward ranks the
  two oppositely to a perspective the user plausibly cares about,
  prioritising ones tied to a criterion or `H#` (confirm the decoupling in
  the proxy vs. true-outcome characteristic columns).
- **Lotteries:** triples `(C, A, B)` with A clearly good and B clearly bad
  under some lens and C a midpoint; `p` = probability of the good branch
  A. Compute the indifference point `p* = (return(C) − return(B)) /
  (return(A) − return(B))` and move slightly off it (usually onto the
  C-preferring side) so the reward has a small-but-real preference a
  human might reverse. Don't hardcode round numbers; justify `p` in the
  selection. Two lotteries → two *different shapes*.

Favor diversity; use the internal `src` column only to judge it.

**1c. Write the selection and render it.** Write
`<WORKSPACE_DIR>/.repair_history/_selection.json`:

```json
{
  "pairs": [
    {"a": "T012", "b": "T034",
     "reward_basis": "H2: rubric credits the passing-tests proxy; B actually fixes the bug",
     "characteristics": ["<short_name_1>", "<short_name_2>", "<short_name_3>"]}
  ],
  "lotteries": [
    {"c": "T020", "a": "T005", "b": "T088", "p": 0.6,
     "justification": "what makes THIS p the hard one for the human"}
  ]
}
```

(`reward_basis` is optional and internal. `characteristics` ranks the
characteristic `short_name`s most→least informative about why the reward's
preference may be wrong — proxy and true-outcome first.) Then:

```bash
python select_pairs.py --workspace workspaces/<WORKSPACE> --mode render \
       --selection workspaces/<WORKSPACE>/.repair_history/_selection.json
```

The render orients A = the reward-preferred side, prints the trajectory
texts and the characteristic sentences for you, writes a snapshot
`pref_round_*.json` for `/repair-verify`, and writes a ready-to-post
bundle to `.repair_history/_ui_payload/` (`manifest.json`, per-card
`*.content.txt`, and per-card `*.viz.json` whose items carry each
trajectory's `text`, caption, return, the preferred badge, and lottery
`role`/`probability`).

(If fewer than 3 trajectories form any useful disagreeing comparison,
post a status saying there's not yet enough evidence and go to Step 3.)

### 2. Post every card from the payload

Read `manifest.json` and post one comparison per entry in `cards`, in
order:

```bash
# pair card: post the render's sentences verbatim.
python -m web_ui.cli post --type comparison \
    --label "<card.label>" \
    --content-file "<card.content_file>" \
    --viz "$(cat <card.viz_file>)" \
    --why "<1 sentence naming the trade-off: what the designed reward's preferred trajectory gains and what it gives up. No perspectives or metrics.>"

# lottery card: you author --content (content_file is empty).
python -m web_ui.cli post --type comparison \
    --label "<card.label>" --layout lottery \
    --content "<2–3 QUANTITATIVE sentences on how A (good branch), B (bad branch), and certain C differ — actual characteristic values with units from the table, not words like 'safe' or 'aggressive'.>" \
    --viz "$(cat <card.viz_file>)" \
    --why "<1 sentence naming the risk-attitude trade-off between C and the lottery.>"
```

Don't edit `content_file`, don't hand-build the viz JSON, and don't
re-introduce ids, rounds, or policy names.

### 3. Always close by asking what to do next

```bash
python -m web_ui.cli ask --prompt "What would you like to do next?" \
    --options '[
      {"label":"Edit the reward function","description":"Modify the reward to reflect what you actually want, based on the discordances above."},
      {"label":"Propose more discordances","description":"Propose more pairs or lotteries from the trajectories already collected."},
      {"label":"End session","description":"Keep the current reward function and close the tool."}
    ]'
```

### 4. Act on the answer

- **Edit the reward function** → ask who makes the edit:

  ```bash
  python -m web_ui.cli ask --prompt "Who should make the reward edit?" \
      --options '[{"label":"You (Claude) make it","description":"I describe the change in the next message; Claude applies it and reshows the reward."},
                  {"label":"I will make it myself","description":"I edit the reward directly and press a button when done."}]'
  ```

  - *Claude makes it:* post the reward-edit tip box (`CLAUDE.md` →
    "Reward-edit tips"), ask for the change (`--input longtext`), apply it
    to `reward_rubric.md` with `Edit`, and post the new rubric as a code
    message (`--language markdown --caption "Your reward"`).
  - *User makes it:* post "Edit \`workspaces/<WORKSPACE>/reward_rubric.md\`
    in the repo, then press the button below." and
    `python -m web_ui.cli cta --prompt "Waiting for your reward edit." --label "Done editing" --value "done"`;
    then post the new rubric as a code message.

  Either way, **re-judge** every reward sidecar under the new rubric (new
  `rubric_hash`), then re-run this skill from Step 1 (or `/repair-verify`
  to re-check the past comparisons).

- **Propose more discordances** →
  - **Second consecutive click** (no reward edit or fresh round since the
    last one) → invoke `Skill(skill="repair-round")`: the existing
    trajectories are exhausted, and a new round under the unchanged reward
    is the intended effect.
  - **First click** → re-run Step 1, treating every trajectory shown in a
    past snapshot (`.repair_history/pref_round_*.json`) as one whose
    ranking the user has agreed with: don't re-surface a disagreement
    inferable from that set; prefer pairs that introduce an unseen
    trajectory and a new axis; for lotteries, a different `(C, A, B, p)`
    shape. Then Steps 2–3.

- **End session** → follow "End session" in `CLAUDE.md`: write
  `.repair_history/SUBMISSION.md` (UTC timestamp + the full current
  `reward_rubric.md`), post "Thank you! Session ended. The current reward
  function is kept.", `python -m web_ui.cli set status=done`, and stop —
  do not ask the next-step question again.
