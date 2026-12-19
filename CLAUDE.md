# Discordance-Based Reward Debugger (Automated Reward Repairer)

## What this project is

The user has a task and a reward function for it. This system surfaces
*evidence of reward misspecification* by collecting diverse trajectories,
scoring them with both the designed reward and a set of
alternative-perspective performance metrics (used only under the hood to
select comparisons), and showing the user **trajectory pairs where the
designed reward and a metric disagree on which trajectory is better**.
The pairs are the end product: the user reads them and decides how to edit
the reward.

Claude is part of the system. The user-invocable skills below correspond to
the numbered steps in the spec; each skill that authors a workspace file is
driven by a frozen prompt in `prompts/`.

## Trajectory modes — read this first

Every workspace runs in exactly one of two modes, decided once by
`/repair-setup` and recorded in `workspaces/<name>/workspace.json`:

| | **concrete** | **abstract** |
|---|---|---|
| When | runnable Gym/Gymnasium env, numeric obs/actions, Python reward | the reward is **natural language** (rubric, grading doc, LLM-judge prompt) **or** the policy is a **language model / agentic system** |
| Environment | `env_config.py` with `make_env()` | `env_config.py` with `TASK_DESCRIPTION`, `AGENT_MONITOR` strings |
| Reward | `designed_reward_fn.py` | `reward_rubric.md`, judged by Claude |
| Trajectories | real rollouts (pickles), shown as videos/plots | text written by Claude (JSON), shown as text |
| Contract | `modes/concrete.md` | `modes/abstract.md` |
| Skill bodies | `.claude/skills/<skill>/concrete.md` | `.claude/skills/<skill>/abstract.md` |
| Prompts | `prompts/*.md` | `prompts/abstract/*.md` |

The decision rule and procedure are in
`prompts/trajectory_mode_detection.md`. `python -m runtime.mode
workspaces/<name>` prints a workspace's mode (older workspaces without
`workspace.json` are inferred from their files). Each
`.claude/skills/<skill>/SKILL.md` is a thin **router**: it resolves the
workspace, reads its mode, and follows the matching `concrete.md` or
`abstract.md`. **Read only the current workspace's mode contract and skill
file; never mix instructions across modes.** The scripts
(`select_pairs.py`, `find_informative_pairs.py`) read the mode themselves,
so their command lines are the same in both modes.

Both modes look the same to the user: the same web UI, the same skill
chain, the same comparison cards (text in place of videos for abstract).
Never say "concrete", "abstract", or "mode" to the user — use the
plain-language names in `prompts/trajectory_mode_detection.md`.

## Workspaces

Every task-specific file lives in a **workspace** under
`workspaces/<name>/`. The boilerplate (`runtime/`,
`find_informative_pairs.py`, `select_pairs.py`, `prompts/`, `modes/`,
`.claude/skills/`) is workspace-agnostic — it is selected at runtime via
`--workspace workspaces/<name>`.

Each `/repair-*` skill takes the workspace name as `args`
(e.g. `/repair-setup hopper`). The active workspace is persisted to
`.current_workspace` at the repo root, so subsequent skill calls default
to it. To switch workspaces, pass `args` explicitly again.

You can have many workspaces side by side, in either mode; they share
zero state.

## End-to-end workflow

```
/repair-setup <name>  →  launches the web UI, decides the trajectory mode
                          (workspace.json), then writes env_config.py and the
                          reward (designed_reward_fn.py | reward_rubric.md),
                          showing the reward back to the user
/repair-init          →  gather_evidence/trajectory_features.py (characteristics)
                          candidate_performance_metrics/performance_metrics.py
/repair-round         →  one or more rounds of policies + trajectories
                          (rollouts in concrete; Claude-written text in abstract)
                          + features/scores, then automatically continues into
                          /repair-preferences. Claude decides how many rounds
                          (cap: 3 per invocation) from the sufficiency rubric
                          in the mode's skill file.
/repair-preferences   →  Claude reads every collected trajectory (features,
                          plus the texts in abstract mode), the designed reward
                          and the alternative-perspective metrics, and *itself
                          selects* up to 5 pairs + up to 2 lotteries (certain
                          C vs a p-probability lottery over A and B). Each is
                          posted as a comparison card: the two trajectories on
                          top (videos/plots, or text), A = the reward-preferred
                          side, a "why they disagree" line, then a ranked
                          "higher/lower/same {characteristic} (a vs. b)" list.
                          Perspectives drive selection but are never shown.
                          Both kinds are snapshotted for /repair-verify.
/repair-verify        →  after a reward edit, re-scores the snapshotted
                          comparisons under the current reward (recomputed in
                          concrete; re-judged in abstract) and reports which
                          disagreements are resolved.
```

`/repair-init` runs once after `/repair-setup`. `/repair-round` is
append-only across invocations — each call adds the next k rounds and
ends in `/repair-preferences`. `/repair-preferences` can be re-run freely;
it reloads everything from disk and re-scores under the current reward.

## Reward introspection — every stage reads the reward first

Three stages author workspace artifacts: `/repair-init` (characteristics),
`/repair-round` (data-collection policies), and `/repair-preferences`
(comparison selection). **Before doing its work, each must read the
designed reward — `designed_reward_fn.py` or `reward_rubric.md` — and
reason explicitly about how its output will help surface that reward's
flaws.**

`/repair-init` reads the reward directly (it enumerates the reward's terms
/ criteria via the mode's `trajectory_features_prompt.md`, separating each
proxy from the true outcome it stands in for); it does **not** write the
decomposition. `/repair-round` and `/repair-preferences` generate or
refresh the persisted *reward decomposition* before authoring policies /
selecting comparisons.

### The reward decomposition artifact

Path: `workspaces/<name>/.repair_history/_reward_analysis.md`. It is an
**internal** analysis file — never shown to the user, never posted to the
web UI. It holds a term-by-term (or criterion-by-criterion) breakdown of
the reward plus numbered **exploit hypotheses** `H1, H2, …`. The authoring
spec, including its `<!-- reward-hash: … -->` stamp, is the mode's
`reward_decomposition_prompt.md` (`prompts/` or `prompts/abstract/`).

A stage that needs the decomposition computes the current reward hash; if
the file's stamp matches it reuses it, otherwise it regenerates it. The
hypothesis IDs connect the stages: policies make each hypothesis *occur*,
and selection surfaces comparisons where a hypothesis *actually drove the
reward's preference*. Nothing about it — terms, hypotheses, or the word
"exploit" — is ever posted to the user.

## Web UI — the user-facing channel

During every `/repair-*` skill, the user interacts with the system through
a local web UI at **http://127.0.0.1:8000**, not the terminal.
`/repair-setup` launches the server (idempotent) and clears any prior
session feed. Every subsequent skill posts its narrative, code,
comparison cards, and visualizations to the UI and asks every question
there. Until then the user has nothing to look at.

**Do not print user-facing narrative to the terminal during a `/repair-*`
skill.** Use `python -m web_ui.cli post` for every message the user
should see, and `python -m web_ui.cli ask` for every question the user
should answer — replacing the `AskUserQuestion` tool. Keep your own
chat / terminal output to brief operational status only ("collecting
trajectories…", "round 1 complete", "awaiting answer"); the user reads
the website. The single exception is the one-time URL hint that
`/repair-setup` prints in the terminal so the user knows where to open
their browser.

### Message types (see `web_ui/cli/main.py` for full arg list)

| Use for | `post --type` | Notes |
|---|---|---|
| Plain narrative paragraphs | `markdown` | headers, bold, lists, tables, inline code |
| `designed_reward_fn.py` source (concrete) | `code --language python --caption "designed_reward_fn.py" --content-file <path>` | code is shown in a dark monospace block |
| `reward_rubric.md` (abstract) | `code --language markdown --caption "Your reward" --content-file <path>` | same block, no syntax highlighting |
| A trajectory pair block | `comparison --label "DISCORDANCE 1/7" --content-file render.txt --viz '[{"src":"/workspace/<env>/viz/round{i}/pair{j}/A.mp4","caption":"Designed reward function preferred trajectory"}, {"src":"/workspace/<env>/viz/round{i}/pair{j}/B.mp4","caption":"The alternative trajectory"}]' --why "…"` | videos on top, the `Why they disagree:` line (`--why`) underneath, then one sentence per characteristic from `--content-file`; the first pair is expanded and the rest collapsed |
| A lottery comparison block | `comparison --label "DISCORDANCE 6/7 (lottery)" --layout lottery --content "<plain-English summary of how A, B, C differ>" --viz '[{…"role":"A","probability":0.5}, {…"role":"B","probability":0.5}, {…"role":"C"}]' --why "…"` | `--layout lottery` puts A and B side-by-side on the top row (with their probability badges) and the role-C item below; the lottery's `--content` is an authored **quantitative** summary of how A, B, C differ — actual characteristic values, not qualitative words (the renderer leaves it empty) |
| Light status update | `status` | e.g. "Collecting trajectories…" |
| Visual separator | `divider` | thin dashed line |

Code blocks with `--language python` are syntax-highlighted in the
browser (keywords, strings, comments, numbers, function/class names).

A `--viz` item may carry `"text"` instead of (or as well as) `"src"`:
abstract-mode workspaces put each trajectory's text there and the card
shows it in a bordered text box where a video would go. The
`select_pairs.py --mode render` payload already fills this in.

Mp4/png paths used in `--viz` should start with `/workspace/<env>/…`;
that URL is mapped by the server to `workspaces/<env>/…` on disk, so
the captured-frame videos and rendered plots load directly.

### "Claude is thinking" spinner + short status updates

While a `/repair-*` skill is mid-step (status=`running`) and no
question is pending, the website automatically shows a small "Claude
is thinking…" spinner at the end of the feed. Skills don't have to
toggle it explicitly — it follows the workspace `status` chip, which
is `running` between actions and `awaiting` while a question or CTA
is open.

What skills *should* do: post **one-sentence** `--type status`
messages at key transitions (e.g. "Authoring the next round.",
"Rolling out trajectories.", "Selecting the most informative
comparisons.", "Rendering the visualizations."). Keep them short —
the spinner already conveys "still working"; the status line just
labels *what* the work is.

### Asking the user

```bash
ANSWER=$(python -m web_ui.cli ask \
    --prompt "How would you like to specify the reward function?" \
    --options '[{"label":"Describe it — I'\''ll implement","description":"…"},
                {"label":"I'\''ll write it myself","description":"…"}]')
VALUE=$(printf %s "$ANSWER" | python -c "import json,sys;print(json.load(sys.stdin)['value'])")
```

- Multi-select: add `--multi`; the parsed `value` is a JSON array.
- Single-line: `--input text --placeholder "…"`.
- Long-text (free-form markdown): `--input longtext --prefill-file <md>`.
- **Form** (preferred for structured templates like the reward-design
  template): `--fields '[{"name":…,"label":…,"description":…,"placeholder":…}, …]'`.
  Renders one labelled textarea per field; the returned `value` is a JSON
  object `{name: text, …}`.

### Single button (CTA) — only when the user has something to do first

When the next step needs nothing from the user, do not post a button:
call the next skill directly via the `Skill` tool. Post a
**call-to-action button** only when the user must finish something
first (e.g. writing the reward file), and never tell them to type a
slash-command in the terminal:

```bash
ANSWER=$(python -m web_ui.cli cta \
    --prompt "The environment is set up. Press when your reward function is written." \
    --label  "Identify possible flaws" \
    --value  "repair-init")
NEXT=$(printf %s "$ANSWER" | python -c "import json,sys;print(json.load(sys.stdin)['value'])")
```

Then invoke the next skill via the `Skill` tool with `skill="$NEXT"`.
The cta blocks until the user clicks; this is how skills chain through
the website.

### Hidden answered questions

Once the user submits an answer (or clicks a CTA), the corresponding
card is removed from the feed. The agent still receives the value
through the `ask` / `cta` stdout — only the visual record disappears,
keeping the feed focused on what's currently pending.

`ask` long-polls until the user submits, then prints `{"value": "…",
"notes": null}` on stdout. The agent reads `value` and acts on it. Do
**not** call the `AskUserQuestion` tool inside a `/repair-*` skill.

### Launch / lifecycle

```bash
python -m web_ui.cli launch                              # idempotent
python -m web_ui.cli clear                               # reset the feed (fresh session)
python -m web_ui.cli set workspace=<name> status=running # header chip
python -m web_ui.cli stop                                # at session end (optional)
```

`launch` is safe to call repeatedly — it no-ops if the server is
already running. `clear` is the right thing to call at the top of
`/repair-setup` so each new session starts with an empty feed.

## User-facing tone

Skills follow these tone rules in every message they send the user:

- **Never list internal filenames, directories, or boilerplate scripts.**
  Talk in terms of outcomes ("setting up the environment", "looking for
  evidence of misalignment", "surfacing the disagreements"), not
  implementation details.
- **Never refer to any behavior, reward, or trajectory as "correct" or
  "incorrect."** At most, say something is *possibly* correct/incorrect.
  Whether a behavior is actually correct is always the user's call —
  the system surfaces evidence, not verdicts.
- **The alternative-perspective metrics are under-the-hood selection
  signals only.** Never mention a perspective, candidate performance
  metric, metric id, or "stakeholder" in anything posted to the user.

## Skill chaining — always tell the user what to run next

Every skill, in either mode, must end by telling the user, **on the web UI**, what they
can run next. Never finish a skill without either (a) posting a
markdown message that names the next skill explicitly, or (b) calling
`python -m web_ui.cli ask` with the relevant options. **Do not** use
the `AskUserQuestion` tool inside a `/repair-*` skill — the website is
the channel. The expected chain is:

- `/repair-setup` → post that the user should run `/repair-init`.
- `/repair-init` → post that the user should run `/repair-round`.
- `/repair-round` → after surfacing disagreements on the website, **ask**
  the user via `web_ui.cli ask` whether they want to (1) **Edit the
  reward function**, (2) **Propose more discordances** from the
  trajectories already collected, or (3) **End session**.
  (The "Edit the reward function" option
  then asks whether the user or Claude makes the edit; the Claude path
  posts the reward-edit tip box to the web UI.)
- `/repair-preferences` → same closing question as `/repair-round`,
  asked via `web_ui.cli ask`.
- `/repair-verify` → ask via `web_ui.cli ask` whether to look for new
  disagreements, collect more evidence first, or **End session**.

### End session

When the user picks **End session**, treat the workspace's current reward
file as the final answer — `designed_reward_fn.py` (concrete) or
`reward_rubric.md` (abstract): write
`workspaces/<name>/.repair_history/SUBMISSION.md` containing a UTC
timestamp and the full current reward source, post a confirmation to
the web UI (`python -m web_ui.cli post --type markdown --content "Thank you!
Session ended. The current reward function is kept."` and
`python -m web_ui.cli set status=done`), and stop — do not ask the
next-step question again, offer further steps, run more rounds, or
edit the reward afterward. Because
it is irreversible, only do this when the user explicitly selects it.

### Reward-edit tips (post to the web UI when asked to edit the reward)

Whenever the user asks Claude to modify the reward (the Claude branch
of the "Edit the reward function" option), post this tip box on the
web UI before requesting or applying the edit:

```bash
python -m web_ui.cli post --type markdown --content "💡 **Tips for guiding a reward edit**
- Be concrete: name the term to change, and — if you can — which discordances you agree with (e.g. \"I agree with discordances 1, 2, and 4\").
- You can pin an edit to an outcome: e.g. \"increase this penalty until the ranking in discordance 2 flips,\" and Claude will solve for the smallest change that produces it."
```

For a rubric reward (abstract mode), "solve for the smallest change"
means editing the rubric and re-judging the affected trajectories to
confirm the ranking flipped.

These rules apply to every skill in `.claude/skills/`, in both modes. If a skill's own
`SKILL.md` doesn't repeat them, they still apply.

## File layout

```
automated_reward_repairer/
├── CLAUDE.md                            # shared rules (this file)
├── modes/{concrete,abstract}.md         # per-mode workspace contracts
├── select_pairs.py                      # Claude-driven pair selection (dump + render); mode-aware
├── find_informative_pairs.py            # record loading + /repair-verify snapshot check; mode-aware
├── .current_workspace                   # name of the active workspace
│
├── runtime/
│   ├── workspace.py                     # --workspace flag + sys.path/cwd setup
│   ├── mode.py                          # read/write workspace.json (the trajectory mode)
│   ├── detect_mode_signals.py           # evidence scan used during mode detection
│   ├── abstract_io.py                   # abstract: trajectory JSON + sidecar paths + rubric hash
│   ├── env_loader.py, rollout.py        # concrete: env + rollouts
│   ├── trajectory_io.py                 # concrete: pickle save/load
│   ├── compute_features.py              # concrete: batch-apply Trajectory2Features
│   └── run_round.py, run_round_parallel.py   # concrete: roll out + featurize a round
│
├── prompts/
│   ├── trajectory_mode_detection.md     # the concrete-vs-abstract decision rule
│   ├── *.md                             # concrete-mode authoring prompts
│   └── abstract/*.md                    # abstract-mode authoring prompts (+ abstract_rollout_prompt.md)
│
├── .claude/skills/<skill>/{SKILL.md (router), concrete.md, abstract.md}
├── web_ui/                              # the local web UI (both modes)
│
└── workspaces/<name>/                   # layout per mode: see modes/*.md
```

## How the workspace flag works

`runtime/workspace.py:activate(path)`:
1. resolves `path` (or reads `.current_workspace` if `path` is `None`),
2. prepends the workspace directory to `sys.path` so imports like
   `import env_config` and `from gather_evidence.trajectory_features import
   Trajectory2Features` resolve against the workspace,
3. chdirs into the workspace so relative paths in `trajectory_io.py` /
   `compute_features.py` land under the workspace.

The CLI entrypoints (`runtime.run_round`, `select_pairs.py`,
`find_informative_pairs.py`) call `activate()` right after argparse; the
mode-aware ones then read `workspace.json` from the (new) cwd. Run them from the repo root.

## How to run the scripts

See the mode contract (`modes/concrete.md` → "How to run the Python
boilerplate", incl. the per-workspace conda env; `modes/abstract.md` →
"How to run the scripts"). `python -m runtime.mode` and `web_ui.cli`
commands run under any Python. If `.current_workspace` is set,
`--workspace` may be omitted.
