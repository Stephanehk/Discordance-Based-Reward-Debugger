---
name: repair-verify
description: Check whether the updated reward resolves the disagreements surfaced by past /repair-preferences runs. Re-scores every saved pair and lottery under the current reward (recomputed for Python rewards, re-judged for written rubrics) and reports on the web UI which disagreements are now resolved. Use after the user edits the reward and wants to confirm the fix.
---

# /repair-verify — router: confirm the reward fix addresses past disagreements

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

- `concrete` → Read `.claude/skills/repair-verify/concrete.md` and follow it
  from the top. The workspace contract is `modes/concrete.md`.
- `abstract` → Read `.claude/skills/repair-verify/abstract.md` and follow it
  from the top. The workspace contract is `modes/abstract.md`.

Read **only** the file for this workspace's mode and do not mix
instructions across modes. Both modes use the web UI as the only
user-facing channel (`python -m web_ui.cli post` / `ask`; never the
`AskUserQuestion` tool), the same tone rules, and the same skill chain —
see `CLAUDE.md`. Never mention the mode to the user.
