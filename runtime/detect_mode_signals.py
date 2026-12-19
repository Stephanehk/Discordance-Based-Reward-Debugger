"""Collect mechanical evidence for the trajectory-mode decision.

This does NOT decide the mode — Claude does, applying
prompts/trajectory_mode_detection.md. It scans the files/directories the user
pointed at and reports which signals appear, with example hits, so the
decision is grounded in what is actually in the code.

    python -m runtime.detect_mode_signals <path> [<path> ...] [--reward <path>]

`--reward` marks the path the user says holds the reward function (a file);
its extension and contents get extra scrutiny. Prints JSON to stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

SCAN_EXT = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg", ".rst"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "site-packages",
             "build", "dist", ".mypy_cache", ".pytest_cache", "wandb", "outputs"}
MAX_FILES = 4000
MAX_BYTES = 400_000

# signal name -> (regex, which mode it points toward)
SIGNALS: dict[str, tuple[str, str]] = {
    # --- concrete: a runnable, numeric RL environment ---
    "gym_import": (r"^\s*(import|from)\s+(gymnasium|gym)\b", "concrete"),
    "gym_env_class": (r"class\s+\w+\(\s*(gym|gymnasium)\.Env\s*\)|\(\s*Env\s*\)", "concrete"),
    "numeric_spaces": (r"spaces\.(Box|Discrete|MultiDiscrete|MultiBinary)\s*\(", "concrete"),
    "step_returns_reward": (r"def\s+step\s*\(\s*self\s*,\s*\w+", "concrete"),
    "simulator": (r"\b(mujoco|pybullet|robosuite|metaworld|isaacgym|box2d|dm_control)\b", "concrete"),
    "python_reward_fn": (r"def\s+\w*reward\w*\s*\(\s*(self\s*,\s*)?(obs|state|observation)", "concrete"),
    # --- abstract: a language-model policy / agentic system ---
    "llm_sdk_import": (r"^\s*(import|from)\s+(openai|anthropic|litellm|langchain\w*|"
                       r"llama_index|vllm|google\.generativeai|google\.genai|mistralai|"
                       r"cohere|ollama|together|groq|dspy|autogen|crewai|smolagents|"
                       r"claude_agent_sdk|inspect_ai)\b", "abstract"),
    "llm_generate_call": (r"\.(chat\.completions\.create|messages\.create|responses\.create|"
                          r"generate\(|completion\()", "abstract"),
    "chat_messages": (r"[\"']role[\"']\s*:\s*[\"'](system|user|assistant)[\"']", "abstract"),
    "agent_tooling": (r"\b(tool_calls|tool_use|function_call|ToolCall|AgentExecutor|"
                      r"system_prompt|SYSTEM_PROMPT|max_turns|agent_loop)\b", "abstract"),
    "text_spaces": (r"spaces\.Text\s*\(", "abstract"),
    "agentic_task_words": (r"\b(SWE-bench|swebench|terminal-bench|webarena|sandbox|"
                           r"docker exec|shell command|exploit|CTF|repository patch)\b", "abstract"),
    # --- abstract: a natural-language reward / LLM judge ---
    "llm_judge": (r"\b(llm[_-]?judge|LLM-as-a-judge|judge_model|grader_prompt|"
                  r"grading_prompt|rubric|score (it|the response) (from|on a scale))\b",
                  "abstract"),
}


# This tool's own checkout (often cloned inside the user's project) is never
# evidence about the user's task.
TOOL_ROOT = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _iter_files(paths):
    n = 0
    for p in paths:
        if os.path.isfile(p):
            yield p
            n += 1
            continue
        for root, dirs, files in os.walk(p):
            if os.path.realpath(root) == TOOL_ROOT:
                dirs[:] = []
                continue
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")
                       and os.path.realpath(os.path.join(root, d)) != TOOL_ROOT]
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in SCAN_EXT:
                    yield os.path.join(root, f)
                    n += 1
                    if n >= MAX_FILES:
                        return


def _scan(path):
    try:
        with open(path, "r", errors="replace") as f:
            text = f.read(MAX_BYTES)
    except OSError:
        return {}
    hits = {}
    for name, (pat, _mode) in SIGNALS.items():
        for m in re.finditer(pat, text, flags=re.MULTILINE | re.IGNORECASE):
            line_no = text.count("\n", 0, m.start()) + 1
            line = text.splitlines()[line_no - 1].strip() if text else ""
            hits.setdefault(name, []).append((line_no, line[:160]))
            if len(hits[name]) >= 3:
                break
    return hits


def _reward_file_report(path):
    if not path:
        return None
    rep = {"path": path, "exists": os.path.exists(path)}
    if not rep["exists"]:
        return rep
    ext = os.path.splitext(path)[1].lower()
    rep["extension"] = ext
    rep["is_natural_language_file"] = ext in {".md", ".txt", ".rst", ""} or (
        ext in {".yaml", ".yml", ".json"})
    if ext == ".py":
        hits = _scan(path)
        rep["python_reward_calls_llm"] = bool(
            hits.get("llm_sdk_import") or hits.get("llm_generate_call") or hits.get("llm_judge"))
        rep["python_reward_over_obs"] = bool(hits.get("python_reward_fn"))
    return rep


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="runtime.detect_mode_signals")
    p.add_argument("paths", nargs="*")
    p.add_argument("--reward", default=None, help="path the user says holds the reward")
    args = p.parse_args(argv)

    paths = list(args.paths)
    if args.reward and args.reward not in paths:
        paths.append(args.reward)

    totals = {name: 0 for name in SIGNALS}
    examples: dict[str, list] = {}
    n_files = 0
    for f in _iter_files(paths):
        n_files += 1
        for name, hits in _scan(f).items():
            totals[name] += len(hits)
            ex = examples.setdefault(name, [])
            for line_no, line in hits:
                if len(ex) < 4:
                    ex.append(f"{f}:{line_no}: {line}")

    leaning = {"concrete": 0, "abstract": 0}
    for name, count in totals.items():
        if count:
            leaning[SIGNALS[name][1]] += 1
    out = {
        "files_scanned": n_files,
        "signals": {k: {"count": v, "points_to": SIGNALS[k][1], "examples": examples.get(k, [])}
                    for k, v in totals.items() if v},
        "distinct_signals_by_mode": leaning,
        "reward_file": _reward_file_report(args.reward),
        "note": ("Evidence only. Apply prompts/trajectory_mode_detection.md to decide; "
                 "keyword hits can be incidental (e.g. an LLM used for logging)."),
    }
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
