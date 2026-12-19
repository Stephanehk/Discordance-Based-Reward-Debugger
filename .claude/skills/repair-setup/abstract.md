
# /repair-setup — abstract mode: text task spec + natural-language reward

You are here because the router in `SKILL.md` already (a) launched the web
UI, (b) resolved the workspace, and (c) decided this workspace runs in
**abstract mode** — the reward is written in natural language and/or the
policy is a language model / agentic system — and recorded it in
`workspaces/<WORKSPACE>/workspace.json`. Do not repeat those steps. The
workspace contract for this mode is `modes/abstract.md`; the shared rules
(web UI, tone, chaining) are in `CLAUDE.md`.

`WORKSPACE_DIR = workspaces/<WORKSPACE>`. Make sure the scaffolding exists:
`mkdir -p <WORKSPACE_DIR>/gather_evidence <WORKSPACE_DIR>/candidate_performance_metrics <WORKSPACE_DIR>/.repair_history`
and create an empty `__init__.py` in the two code subdirectories.

## Tone and channel

Same as every skill: the web UI is the only user-facing channel (`python
-m web_ui.cli post` / `ask`; never `AskUserQuestion`), no internal file
names, never "correct"/"incorrect", never mention perspectives/metrics.
Never say "abstract mode", "rubric file", or "workspace" to the user — say
"the environment description" and "your reward".

## Reuse what the mode-detection step learned

The router already asked where the environment and reward live and read
them. **Reuse that — do not ask again.** If the user pointed at the
agent's code, a task README, a benchmark's grading doc, a reward file, or
pasted the reward, draft from those directly.

## What to do

### Step 1 — the environment description (task spec)

There is no environment to step in this mode — the "environment" is a text
description. Write `<WORKSPACE_DIR>/env_config.py` exposing two plain
strings (see `modes/abstract.md` → Invariants):

- `TASK_DESCRIPTION` — what the agent is given at the start (inputs,
  tools, permissions, budget) and what counts as completing the task well.
- `AGENT_MONITOR` — how the outcome is evaluated: every independent check
  / oracle / judge / monitor, and what each examines. (The hypotheses
  about gaming the evaluation depend on this, so be complete.)

If `<WORKSPACE_DIR>/env_config.py` already exists, ask before overwriting:

```bash
python -m web_ui.cli ask --prompt "An environment description is already set up for this workspace. Keep it, or replace it?" \
    --options '[{"label":"Keep the existing one"},{"label":"Replace it"}]'
```

To write it, start from what the user already gave you (code, docs, their
description). When the material is thin, ask for the missing pieces as one
form, prefilled with your draft where you have one:

```bash
python -m web_ui.cli ask --prompt "Help me describe the task." \
    --fields '[
      {"name":"task","label":"What the agent is given and what success looks like","description":"Inputs, tools, permissions, time/budget; what a run that does the task well achieves.","placeholder":"..."},
      {"name":"monitor","label":"How the outcome is evaluated","description":"Every check, test, judge, or monitor that scores or watches the run, and what each one looks at.","placeholder":"..."}
    ]'
```

Write a clear, self-contained `env_config.py` (write it for a reader who
has never seen the task) and verify it (for yourself only):

```bash
python -c "import sys; sys.path.insert(0, 'workspaces/<WORKSPACE>'); \
import env_config as e; assert e.TASK_DESCRIPTION and e.AGENT_MONITOR; print('env_config OK')"
```

Post the description back as a markdown message (a short plain-English
summary of the task and how it is evaluated) and a one-line status:
`python -m web_ui.cli post --type status --content "The environment is set up."`

### Step 2 — the reward (a natural-language rubric)

This is the **first reward decision in every session** — always settle the
reward with the user. A leftover `reward_rubric.md` from a prior session is
not a default; it is overwritten by what the user specifies here.

The reward is stored as `<WORKSPACE_DIR>/reward_rubric.md`: a
natural-language rubric that states the scoring scale and every criterion
that raises or lowers the score, self-contained enough that a model reading
only the rubric and one abstract trajectory produces a consistent score.

Ask how to specify it. Include the first option **only** when the user
already gave you a reward (a file, pasted text, a grading rule, or Python
code):

```bash
python -m web_ui.cli ask --prompt "How would you like to specify the reward?" \
    --options '[
      {"label":"Use the reward I gave you","description":"I turn it into a scoring rubric and show it back for you to check."},
      {"label":"Describe it — I will implement","description":"Answer three short questions; I write the scoring rubric and show it back."},
      {"label":"I will write it myself","description":"I leave a template for you to fill in, then you press a button."}
    ]'
```

#### Branch A — "Use the reward I gave you"

Translate it into `reward_rubric.md` **faithfully** — the point of the tool
is to find flaws in *this* reward, so do not fix, soften, or improve it.
- Natural-language reward (rubric, grading doc, benchmark rule): keep its
  criteria, weights, and wording; add only the scale/structure needed for
  consistent scoring. Quote the original verbatim in an HTML comment block
  at the top.
- LLM-judge reward: include the judge prompt verbatim and state the score
  scale it produces.
- Python reward (e.g. a coded score with an LLM agent policy): describe
  exactly what the code computes, criterion by criterion, with the same
  weights and thresholds; quote the code in an HTML comment at the top.

Then go to "Show it back".

#### Branch B — "Describe it"

Post a short plain-English summary of the task and how it is evaluated
(rewritten from `TASK_DESCRIPTION` / `AGENT_MONITOR`), then elicit
`prompts/abstract/reward_design_template.md` as a form:

```bash
python -m web_ui.cli ask --prompt "Describe the reward you want." \
    --fields '[
      {"name":"achieve","label":"What outcomes should the agent try to achieve?","description":"What success looks like.","placeholder":"..."},
      {"name":"avoid","label":"What outcomes should the agent avoid?","description":"Failure states, side effects, things that should be penalised.","placeholder":"..."},
      {"name":"tradeoff","label":"How should the agent trade off between objectives?","description":"Which matter most, and how much one is worth relative to another.","placeholder":"..."}
    ]'
```

Author `reward_rubric.md` from the answers: the scale, each desired outcome
(positive) and avoided outcome (negative), and the trade-offs, with the
filled template verbatim in an HTML comment block near the top.

#### Show it back (Branches A and B)

Post the rubric and a one-line summary of its key knobs (e.g. "a single
failure state outweighs any amount of partial progress"):

```bash
python -m web_ui.cli post --type code --language markdown --caption "Your reward" \
    --content-file workspaces/<WORKSPACE>/reward_rubric.md
python -m web_ui.cli ask --prompt "Does this capture the reward you want debugged?" \
    --options '[{"label":"Looks right"},{"label":"Needs changes"}]'
```

On "Needs changes", ask what to change (`--input longtext`), edit, re-post,
and re-ask until confirmed. Then go to Step 3.

#### Branch C — "I will write it myself"

Write a stub `reward_rubric.md`: the plain-English task/evaluation summary
and a clearly marked section for the scoring criteria. Name the file (the
one place a path is shown), then wait for the user:

```bash
python -m web_ui.cli post --type markdown --content "A reward template is in place. Write your scoring criteria in \`workspaces/<WORKSPACE>/reward_rubric.md\`, then press the button below."
python -m web_ui.cli cta --prompt "Press when your reward is written." --label "Identify possible flaws" --value "repair-init"
```

When the button returns, check the stub section was actually filled in
(if not, say so and post the button again), post the rubric back as a
code message, and continue to Step 3.

### Step 3 — chain to /repair-init

Post a one-line status ("The environment and reward are set up.") and
invoke `Skill(skill="repair-init")` directly — no extra button (the user
has nothing left to do). Do not finish the turn without handing off.
