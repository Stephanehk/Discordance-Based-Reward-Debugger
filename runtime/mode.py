"""Per-workspace trajectory mode: "concrete" (real rollouts) or "abstract" (text).

Every workspace runs in exactly one of two modes:

  concrete  — the environment is a runnable Gym/Gymnasium env and the reward is
              a Python function `designed_reward_fn(obs, act, next_obs)`.
              Trajectories are real rollouts of (obs, act, next_obs).
  abstract  — the reward is written in natural language (a rubric / text file /
              LLM-judge prompt) OR the policy is a language model / agentic
              system. Trajectories are short text descriptions of plausible
              runs that Claude writes and scores.

The mode is decided once, in /repair-setup (see
prompts/trajectory_mode_detection.md), and persisted to
`workspaces/<name>/workspace.json`:

    {"mode": "abstract", "reasons": ["..."], "detected_at": "<UTC iso>"}

Workspaces created before this file existed have no workspace.json; their mode
is inferred from which files exist (reward_rubric.md -> abstract,
designed_reward_fn.py -> concrete, then env_config.py contents).

CLI (run from the repo root):

    python -m runtime.mode workspaces/<name>                 # print the mode
    python -m runtime.mode workspaces/<name> --explain       # mode + where it came from
    python -m runtime.mode workspaces/<name> --set abstract \
        --reason "reward is a written rubric" --reason "policy is an LLM agent"

With no workspace argument, `.current_workspace` is used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

MODES = ("concrete", "abstract")
MODE_FILE = "workspace.json"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_workspace_dir(workspace: str | None) -> str:
    if workspace is None:
        marker = os.path.join(REPO_ROOT, ".current_workspace")
        if not os.path.exists(marker):
            raise SystemExit("no workspace given and .current_workspace is not set")
        workspace = open(marker).read().strip()
    if os.path.isdir(workspace):
        return os.path.abspath(workspace)
    candidate = os.path.join(REPO_ROOT, "workspaces", workspace)
    if os.path.isdir(candidate):
        return candidate
    # The workspace may not exist yet (e.g. --set during /repair-setup).
    if os.sep in workspace or workspace.startswith("workspaces"):
        return os.path.abspath(workspace)
    return candidate


def _infer_from_files(ws_dir: str) -> tuple[str | None, str]:
    """Infer the mode of a workspace that has no workspace.json."""
    if os.path.exists(os.path.join(ws_dir, "reward_rubric.md")):
        return "abstract", "inferred: workspace has reward_rubric.md"
    if os.path.exists(os.path.join(ws_dir, "designed_reward_fn.py")):
        return "concrete", "inferred: workspace has designed_reward_fn.py"
    env_cfg = os.path.join(ws_dir, "env_config.py")
    if os.path.exists(env_cfg):
        src = open(env_cfg).read()
        if "def make_env" in src:
            return "concrete", "inferred: env_config.py defines make_env()"
        if "TASK_DESCRIPTION" in src:
            return "abstract", "inferred: env_config.py is a text task spec"
    return None, "unknown: no workspace.json and no recognisable files"


def read_mode_info(workspace_dir: str) -> dict:
    """Return {"mode": str|None, "source": str, "reasons": [...]}."""
    path = os.path.join(workspace_dir, MODE_FILE)
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        mode = data.get("mode")
        if mode not in MODES:
            raise SystemExit(f"{path}: mode must be one of {MODES}, got {mode!r}")
        return {"mode": mode, "source": MODE_FILE, "reasons": data.get("reasons", [])}
    mode, why = _infer_from_files(workspace_dir)
    return {"mode": mode, "source": why, "reasons": []}


def get_mode(workspace_dir: str | None = None, default: str = "concrete") -> str:
    """The workspace's mode. `workspace_dir=None` means the current directory
    (scripts call this after runtime.workspace.activate() has chdir'd into the
    workspace)."""
    ws = os.getcwd() if workspace_dir is None else workspace_dir
    mode = read_mode_info(ws)["mode"]
    return mode or default


def set_mode(workspace_dir: str, mode: str, reasons: list[str] | None = None) -> str:
    if mode not in MODES:
        raise SystemExit(f"mode must be one of {MODES}, got {mode!r}")
    os.makedirs(workspace_dir, exist_ok=True)
    path = os.path.join(workspace_dir, MODE_FILE)
    payload = {
        "mode": mode,
        "reasons": list(reasons or []),
        "detected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="runtime.mode")
    p.add_argument("workspace", nargs="?", default=None)
    p.add_argument("--set", choices=MODES, default=None)
    p.add_argument("--reason", action="append", default=[])
    p.add_argument("--explain", action="store_true")
    args = p.parse_args(argv)

    ws_dir = _resolve_workspace_dir(args.workspace)
    if args.set:
        path = set_mode(ws_dir, args.set, args.reason)
        print(args.set)
        print(f"[mode] wrote {os.path.relpath(path, REPO_ROOT)}", file=sys.stderr)
        return 0

    info = read_mode_info(ws_dir)
    if info["mode"] is None:
        print("unknown")
        print(f"[mode] {info['source']}", file=sys.stderr)
        return 1
    print(info["mode"])
    if args.explain:
        print(f"source: {info['source']}")
        for r in info["reasons"]:
            print(f"reason: {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
