
# /repair-verify — abstract mode: re-judge, then re-check past disagreements

Every `/repair-preferences` run saves a snapshot of the surfaced pairs and
lotteries. Because the reward here is a rubric judged by a model,
verifying a fix means **re-judging** the saved trajectories under the
current `reward_rubric.md`, then re-checking each snapshotted comparison.
The workspace contract is `modes/abstract.md`.

## Tone and channel

The web UI is the only user-facing channel (`post` / `ask`; never
`AskUserQuestion`; terminal output only brief operational status). If the
server isn't running, `python -m web_ui.cli launch`. No file names,
snapshot paths, or scripts; never perspectives/metrics/"stakeholder". A
pair being "resolved" means the reward's preference now matches the
surfaced one — not that the reward is "right" (see `CLAUDE.md`).

```bash
python -m web_ui.cli set workspace=<WORKSPACE> status=running
python -m web_ui.cli post --type status --content "Re-scoring the past comparisons under your current reward."
```

## What to do

### 1. Re-judge stale reward scores

If `.repair_history/` holds no `pref_round_*.json` snapshots, post
"There's nothing to verify yet — no comparisons have been surfaced. Run
/repair-round to collect some first." as a status and stop.

Otherwise compute the current rubric hash
(`runtime.abstract_io.rubric_hash`) and, for every trajectory whose reward
sidecar's `rubric_hash` differs, re-judge it against the current
`reward_rubric.md` and overwrite the sidecar (`designed_reward`, new
`rubric_hash`) — averaging a few independent reads, scale anchored to the
rubric. Characteristics and perspective scores are objective and stay
untouched.

### 2. Run the snapshot check

```bash
python find_informative_pairs.py --workspace workspaces/<WORKSPACE> --check-snapshots
```

It re-scores every pair (and `return(C)` vs `p·return(A) + (1−p)·return(B)`
for every lottery) from the re-judged on-disk scores, reports resolved /
unresolved counts, and prints each still-disagreeing comparison with its
trajectory texts and characteristic sentences. The output is for you —
don't paste it raw.

### 3. Post the summary

```bash
python -m web_ui.cli post --type markdown --content "**Verification result** — N of M previously-surfaced disagreements are now resolved by your reward edit; K still disagree."
```

If everything is resolved, post "Every past disagreement is now resolved
by your reward function." as a status and go to Step 4.

### 3b. Repost each comparison that still disagrees

Post each as `/repair-preferences` would, with the trajectory **texts** as
the viz items (read `trajectory_text` from the trajectory files named in
the snapshot; A = the side the *current* reward prefers):

```bash
# pair
python -m web_ui.cli post --type comparison \
    --label "DISCORDANCE k/N remains" \
    --content-file <file holding that pair's characteristic sentences, copied from the script output> \
    --viz '[{"caption":"Designed reward function'\''s preferred trajectory","return":<r_a>,"text":"<A text>"},
            {"caption":"The alternative trajectory","return":<r_b>,"text":"<B text>"}]' \
    --why "<1 sentence naming the trade-off. No perspectives or metrics.>"

# lottery
python -m web_ui.cli post --type comparison \
    --label "DISCORDANCE k/N remains (lottery)" --layout lottery \
    --content "<2–3 QUANTITATIVE sentences on how A, B, and C differ (characteristic values with units).>" \
    --viz '[{"caption":"Trajectory A","role":"A","probability":<p>,"reward_preferred":<bool>,"return":<r_a>,"text":"<A text>"},
            {"caption":"Trajectory B","role":"B","probability":<1-p>,"reward_preferred":<bool>,"return":<r_b>,"text":"<B text>"},
            {"caption":"Certain (C)","role":"C","reward_preferred":<bool>,"return":<r_c>,"text":"<C text>"}]' \
    --why "<1 sentence naming the risk-attitude trade-off between C and the lottery.>"
```

Build the `--viz` JSON with a small Python snippet (`json.dumps`) rather
than by hand, so quotes in the texts are escaped correctly.

### 4. Always ask whether to continue

```bash
python -m web_ui.cli ask --prompt "Where to next?" \
    --options '[
      {"label":"Look for new disagreements","description":"Re-analyse existing trajectories under the current reward, surfacing up to 5 pairs plus up to 2 lotteries (and a new snapshot)."},
      {"label":"Collect more evidence first","description":"Generate a fresh round of trajectories before re-analysing — useful when existing ones feel exhausted or your edits warrant new probes."},
      {"label":"End session","description":"Keep the current reward function and close the tool."}
    ]'
```

### 5. Act on the answer

- **Look for new disagreements** → run `/repair-preferences` (full
  contract: cards with `--why`, closing three-option question).
- **Collect more evidence first** → run `/repair-round`.
- **End session** → follow "End session" in `CLAUDE.md`: write
  `.repair_history/SUBMISSION.md` (UTC timestamp + full current
  `reward_rubric.md`), post "Thank you! Session ended. The current reward
  function is kept.", `set status=done`, and stop.
- "Other" / decline → just stop.
