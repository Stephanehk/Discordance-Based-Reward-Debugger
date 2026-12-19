"""Abstract-trajectory storage (abstract mode only; see modes/abstract.md).

An *abstract trajectory* is a text description of a plausible run, produced by
Claude "rolling out" a text policy description. There are no (obs, act,
next_obs) transitions and no pickles — each trajectory is a small JSON file:

    gather_evidence/round_{k}_trajectories/{slug}__traj_{i:03d}.json
      {"trajectory_text": "...", "policy_description": "...", "metadata": {...}}

Claude scores every trajectory and writes two sidecars (same basename):

    gather_evidence/round_{k}_trajectory_features/X.json   (stable across reward edits)
      {"features": [...], "names": [[short, desc], ...],
       "metric_values": {name: float, ...}, "source": "..."}
    gather_evidence/round_{k}_trajectory_rewards/X.json    (regenerated on rubric edits)
      {"designed_reward": float, "rubric_hash": "sha1:..."}

Paths are workspace-relative; call after runtime.workspace.activate().
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from typing import Iterator

RUBRIC_FILE = "reward_rubric.md"


def save_trajectory(path: str, trajectory_text: str, metadata: dict,
                    policy_description: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({
            "trajectory_text": trajectory_text,
            "policy_description": policy_description,
            "metadata": metadata,
        }, f, indent=2)


def load_trajectory(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def iter_round_trajectory_files(round_k: int) -> Iterator[str]:
    yield from sorted(glob.glob(f"gather_evidence/round_{round_k}_trajectories/*.json"))


def iter_all_trajectory_files() -> Iterator[str]:
    yield from sorted(glob.glob("gather_evidence/round_*_trajectories/*.json"))


def list_rounds() -> list[int]:
    nums = []
    for d in glob.glob("gather_evidence/round_*_trajectories"):
        m = re.search(r"round_(\d+)_trajectories$", d)
        if m:
            nums.append(int(m.group(1)))
    return sorted(nums)


def _swap_subdir(traj_path: str, new_suffix: str) -> str:
    d, fname = os.path.split(traj_path)
    return os.path.join(d.replace("_trajectories", new_suffix), fname)


def features_path_for(traj_path: str) -> str:
    """.../round_K_trajectories/X.json -> .../round_K_trajectory_features/X.json"""
    return _swap_subdir(traj_path, "_trajectory_features")


def rewards_path_for(traj_path: str) -> str:
    """.../round_K_trajectories/X.json -> .../round_K_trajectory_rewards/X.json"""
    return _swap_subdir(traj_path, "_trajectory_rewards")


def rubric_hash(path: str = RUBRIC_FILE) -> str:
    """The stamp written into reward sidecars and _reward_analysis.md."""
    with open(path, "rb") as f:
        return "sha1:" + hashlib.sha1(f.read()).hexdigest()[:12]
