
# DPS 

This repository contains the experimental code and accompanying scripts for the paper **"Rethinking OOD in Dialogue Agents: From Policy Robustness to Simulator Fidelity via Disentangled Privileged States"**. It comprises three relatively independent sub-projects that share a common RL training engine: **Agent-PPO**, **Multi-turn GRPO**, and **Simulator-PPO**.

> **About the training engine**  
> Multiple subdirectories vendor different versions of VERL (e.g., `mutil-turn-grpo/verl-0.6.1/`, `simulator-ppo/ours-simulator-ppo/verl-0.6.1/`, `simulator-ppo/ours-simulator-ppo/verl-main/`). As a result, system-level capabilities (training loop, distributed execution, FSDP/vLLM/SGLang integration, etc.) are primarily provided by VERL, while this repository’s main contributions focus on **data construction, prompt templates, custom rewards/RewardManagers, and evaluation scripts**.

---

## Overall Architecture

### Core Components
- **Policy/Actor**: the model being optimized (either an Agent or a Simulator).
- **Rollout (generation/sampling)**: generates responses given `prompt/messages`.
- **Reward**: maps the generated output plus dialogue context to a scalar score used by PPO/GRPO.
- **Trainer**: VERL’s `verl.trainer.main_ppo` (and related algorithm implementations) serves as the main entrypoint and orchestrates the training system.

### Unified Dataflow (PPO as an example)

```text
Dataset(Parquet/JSON) -> prompt/messages -> Rollout(response)
                                         -> Reward / RewardManager(score)
                                         -> PPO update (actor/critic)
                                         -> checkpoints / logs / evaluation
```

### Extension Points (Integration with VERL)
- **Function-based custom reward**: configure `custom_reward_function.path` and `custom_reward_function.name` to plug in a Python function for per-sample reward computation.
- **Registry-based RewardManager**: register a RewardManager via `@register("name")` and select it in config to enable batch-level scoring (including parallelism, extra-info handling, and reward tensor filling policies).

---

## Repository Layout and Sub-projects

### `agent-ppo/`: PPO Training for the Agent

- **Scope**: PPO training for an *Agent* (e.g., a math tutor/assistant).
- **Focus**: custom reward design (optionally parallelized) and integration with VERL’s RewardManager interface.

#### Key Files
- **`agent-ppo/math_agent_reward_concurrent.py`**: the main RewardManager implementation.
  - registers `MathRewardManager` via `@register("math_judge")`;
  - uses a thread pool to score batches in parallel via `get_total_reward(...)`;
  - includes compatibility fallbacks for different VERL versions and manual registry injection.
- **`agent-ppo/math_agent_custom_reward.py`**: function-style reward.
  - provides `get_total_reward(...)` and uses an external LLM API as a judge (returns a score in \([0, 1]\));
  - intentionally does not register a RewardManager; suitable for `custom_reward_function.path`.
- **`agent-ppo/inject.py`**: environment injection script.
  - prepends an import statement into site-packages `verl/trainer/main_ppo.py` so the custom RewardManager module is loaded at startup;
  - **note**: this approach relies on a fixed installation path (script shows a Linux path example) and may impact reproducibility.
- **`agent-ppo/ppo-dataset/*.parquet`**: training/eval data (typically includes `messages`, `extra_info`, and `reward_model.ground_truth` fields).

#### Conceptual Call Chain
```text
VERL main_ppo
  -> load parquet
  -> rollout generate response
  -> RewardManager("math_judge") decode + read extra_info/messages
  -> compute reward_tensor
  -> PPO optimization
```

---

### `mutil-turn-grpo/`: Multi-turn GRPO and Interaction Assets

- **Scope**: multi-turn dialogue assets for GRPO (or GRPO-style advantage estimation), including data, prompts, and a pinned VERL code snapshot.
- **Focus**: interaction sample organization and prompt template definitions.

#### Key Files
- **`mutil-turn-grpo/math_agent_prompt.json`**: system prompt for the Tutor/Agent (with strict JSON output constraints).
- **`mutil-turn-grpo/simulator_prompt.json`**: system prompt for the Learner/Simulator (defines the Trust/Info_Gain/Boredom/Intention metrics and output schema).
- **`mutil-turn-grpo/data/`**: multi-turn interaction data (e.g., `math_e2e_interactions.parquet/.xlsx`).
- **`mutil-turn-grpo/1.py`**: a data construction example (Excel -> parquet) producing samples with fields such as `prompt/messages` and `interaction_kwargs`.
- **`mutil-turn-grpo/verl-0.6.1/`**: vendored VERL source for local execution and version alignment.

---

### `simulator-ppo/`: PPO Training and Evaluation Loop for the Simulator

- **Scope**: PPO training for a *Simulator* (a dialogue counterpart, e.g., user/candidate simulator).
- **Focus**: reward shaping, parallel scoring, and offline evaluation/selection driven by target global distribution metrics.

#### Key Files (`simulator-ppo/ours-simulator-ppo/`)

- **Inference service / offline inference**
  - **`ppo_app.py`**: Flask + vLLM inference service exposed via HTTP.
  - **`inference.py`**: offline inference utility (batch generation, `<think>` extraction, Excel export).

- **Reward and parallelism**
  - **`simulator_reward1211.py`**: the main reward function (hard constraints + extensive shaping terms; optionally calls external LLM APIs for evaluation-like sub-rewards).
  - **`simulator_reward_concurrent.py`**: a parallel RewardManager (`@register("concurrent")`) using a thread pool to speed up scoring.
  - **`concurrent_reward_manager.py`**: a generic parallel RewardManager example (DataProto decoding and reward tensor filling).

- **Target metrics, evaluation, and selection**
  - **`compute_target_global_metrics.py`**: computes target global metrics from real data (e.g., intent transition matrix, UQTD diversity targets).
  - **`target_evaluation.py`**: evaluation and data processing utilities (intent classification, parsing, concurrency helpers).
  - **`diversity_judge.py`**: UQTD computation based on SimCSE + clustering + entropy.
  - **`evaluate_and_select.py`**: pairs generated dialogues with real dialogues, computes metrics, and supports model selection.
  - **`ppo-dataset/`**: training/validation data and target metrics artifacts (`target_global_metrics.json`, `train.parquet`, `val.parquet`).

#### Conceptual Call Chain
```text
VERL main_ppo
  -> load parquet (history_messages/extra_info)
  -> rollout generate candidate (often <think> + JSON)
  -> simulator_reward1211.get_total_reward(...) -> scalar reward
  -> (optional) RewardManager("concurrent") for parallel scoring
  -> PPO optimization
  -> evaluate_and_select / target_evaluation for offline evaluation & selection
```

---

## Interface Contracts and Engineering Notes

### `extra_info["messages"]` as the dialogue state carrier
Several reward functions/RewardManagers rely on `extra_info["messages"]` as the dialogue history. In data, it may appear as:
- a `List[Dict]`
- or a wrapped object like `{"items": [...]}` (requiring compatibility parsing)

Therefore, **a stable and documented data schema** is critical for correctness and training stability.

### Reward tensor filling
In VERL-style pipelines, scalar rewards are commonly written at the last token position of the *valid response*:
- compute `valid_len`
- fill: `reward_tensor[i, valid_len - 1] = reward`

### Distinguish the two integration modes
- **Function reward** via `custom_reward_function.path/name`
- **RewardManager** via `@register("name")` and config selection

---

## Suggested Follow-ups (Maintainability & Reproducibility)
- Provide runnable command examples for each pipeline (including environment variables, data paths, and model paths).
- Document the training data schema (field definitions and minimal examples).
- Avoid patching site-packages with scripts like `inject.py`; prefer project-controlled imports/registration to improve reproducibility.
