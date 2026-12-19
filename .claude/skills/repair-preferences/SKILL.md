---
name: repair-preferences
description: Show up to 5 trajectory pairs plus up to 2 lottery comparisons (certain trajectory C vs a p-probability lottery over A and B) on the web UI. For each: the two trajectories (videos/plots, or text for abstract trajectories), a short "why they disagree" line, and one sentence per characteristic contrasting them.
---

# /repair-preferences — router: show preference-label disagreements on the web UI

This skill has one implementation per **trajectory mode** (see `CLAUDE.md`
→ "Trajectory modes"). The mode was decided in `/repair-setup` and is a
property of the workspace.

## Step 0 — resolve the workspace and its mode

1. `WORKSPACE = args` if provided, else read `.current_workspace` at the
   repo root. If neither exists, bring up the web UI
   (`python -m web_ui.cli launch`), post a message asking the user to run
   `/repair-setup` first, and stop.
2. `WORKSPACE_DIR = workspaces/<WORKSPACE>`
3. `MODE=$(python -m runtime.mode <WORKSPACE_DIR>)` — prints `concrete` or
   `abstract` (from `workspace.json`, or inferred for older workspaces).
   If it prints `unknown`, post a message asking the user to run
   `/repair-setup` and stop.

## Step 1 — follow the mode's instructions

- `concrete` → Read `.claude/skills/repair-preferences/concrete.md` and follow it
  from the top. The workspace contract is `modes/concrete.md`.
- `abstract` → Read `.claude/skills/repair-preferences/abstract.md` and follow it
  from the top. The workspace contract is `modes/abstract.md`.

Read **only** the file for this workspace's mode and do not mix
instructions across modes. Both modes use the web UI as the only
user-facing channel (`python -m web_ui.cli post` / `ask`; never the
`AskUserQuestion` tool), the same tone rules, and the same skill chain —
see `CLAUDE.md`. Never mention the mode to the user.
