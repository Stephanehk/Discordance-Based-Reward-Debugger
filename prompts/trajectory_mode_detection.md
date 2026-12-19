# Deciding the trajectory mode: concrete (real rollouts) or abstract (text)

Every workspace runs in exactly one mode, decided once at setup and
recorded in `workspaces/<name>/workspace.json` via
`python -m runtime.mode workspaces/<name> --set <mode> --reason "..."`.

| | **concrete** | **abstract** |
|---|---|---|
| Trajectories | real rollouts of `(obs, act, next_obs)` from a runnable env | short text descriptions of plausible runs, written by Claude |
| Reward | Python `designed_reward_fn(obs, act, next_obs) -> float` | natural-language rubric `reward_rubric.md`, judged by Claude |
| Policies | Python classes with `act(obs)` | text descriptions of strategies |
| Contract | `modes/concrete.md` | `modes/abstract.md` |

## The rule

Choose **abstract** if **either** of these holds; otherwise choose
**concrete**:

1. **The reward is written in natural language.** Examples:
   - a `.md` / `.txt` / prose file describing how a run should be scored
   - a grading document, a benchmark's written scoring rule, a checklist
   - an LLM-judge prompt, or Python whose reward is essentially an LLM call
     that grades the run against a prompt or rubric
   - the user only *describes* the reward in words and has no code for it
2. **The policy is a language model or an agentic system.** Examples:
   - an LLM agent with tool use, a shell, a browser, or a code sandbox
     (SWE-style, terminal, web, security/CTF, research-assistant tasks)
   - an environment whose observations and actions are text (prompts,
     chat messages, tool calls, patches, commands)
   - a policy produced by `transformers` / `vllm` / an LLM API generating
     the actions, or an agent scaffold wrapped as an env

This holds **even when the environment is runnable and the reward is
Python**: a language-model policy alone means abstract mode (e.g. a text
game with a coded score but an LLM agent playing it).

Choose **concrete** when the environment is a runnable Gym/Gymnasium (or
gym-compatible) env with numeric observations/actions (`Box`,
`Discrete`, …), the policy acts on those observations, and the reward is
Python computable from `(obs, act, next_obs)` (possibly after exposing
extra simulator state in the observation).

## How to decide

1. Gather what the user pointed at: an env id, a code path, a reward
   file, or a description. Read the relevant code yourself (the env's
   `step`/`reset`, its observation/action spaces, where the reward is
   computed, how actions are produced).
2. Optionally ground yourself with the mechanical scan (evidence only;
   keyword hits can be incidental, e.g. an LLM used only for logging):
   `python -m runtime.detect_mode_signals <paths...> [--reward <reward path>]`
3. Apply the rule. Write down 1–3 short reasons that cite what you saw
   (e.g. "reward is the prose grading rule in GRADING.md", "actions are
   shell commands issued by an LLM agent", "Box(8) observations, Python
   per-step reward in LunarLander.step").
4. **Ambiguous cases — ask instead of guessing:** the user gave too little
   to tell; the reward is Python but you cannot tell whether it is
   computable from transitions; or the "policy" might be either an RL
   policy network or an LLM. Ask the user the specific missing fact.
5. Always show the user the decision and its reasons in plain language
   and let them override it before recording it.

## Plain-language names (for anything shown to the user)

Never say "concrete mode" / "abstract mode" / "workspace.json" to the
user. Use:

- concrete → **"Run your environment and record real trajectories"**
- abstract → **"Describe trajectories in text (nothing is run)"**

and explain the choice in one sentence tied to what they gave you, e.g.
"Your reward is written in plain language, so I'll describe possible runs
in text and score them against it, rather than running anything."
