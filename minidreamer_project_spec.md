# MiniDreamer: A PlaNet-style World Model for Pixel-based MiniGrid Planning

## 1. Project name

**MiniDreamer: A PlaNet-style world model for pixel-based MiniGrid planning**

## 2. Goal

Build a small research-grade world model agent that learns a latent dynamics model from pixel observations in `MiniGrid-FourRooms-v0`, then uses the learned model for short-horizon planning.

The project should answer:

> Can a compact latent dynamics model trained from partial RGB observations support useful planning in a sparse-reward gridworld?

MiniGrid is a good first target because it is designed as a simple, fast, customizable RL benchmark suite, with discrete actions and goal-oriented environments. FourRooms specifically asks an agent to navigate a four-room maze to reach a green goal; the registered environment is `MiniGrid-FourRooms-v0`.

Reference: [MiniGrid documentation](https://minigrid.farama.org/index.html)

---

## 3. Scope

### In scope

- Pixel-based observations using:
  - `RGBImgPartialObsWrapper`
  - `ImgObsWrapper`
- Environment:
  - MVP: `MiniGrid-FourRooms-v0`
  - Extension: `MiniGrid-DoorKey-*`, `MiniGrid-LockedRoom-v0`, or `MiniGrid-Dynamic-Obstacles-*`
- Learned latent dynamics model
- Reward and termination prediction
- MPC/CEM-style planning in latent space
- PPO baseline for comparison
- Ablations:
  - with image reconstruction vs. without
  - latent size
  - planning horizon
  - stochastic vs. deterministic latent state

### Out of scope for v1

- Full DreamerV3 reproduction
- Actor-critic learning inside imagination
- Minecraft/Crafter-scale environments
- Large video-generation-style world models
- Language-conditioned BabyAI tasks

---

## 4. Technical background

This should be a **PlaNet-lite** implementation. PlaNet learns a latent dynamics model from images and chooses actions through online planning in latent space, using both deterministic and stochastic transition components.

Reference: [PlaNet: Learning Latent Dynamics for Planning from Pixels](https://arxiv.org/abs/1811.04551)

DreamerV3 is the more mature descendant: it learns a world model and improves behavior by imagining future scenarios, but its full implementation is too much for a first project. Use DreamerV3 as conceptual inspiration, not as the implementation target.

Reference: [DreamerV3](https://arxiv.org/abs/2301.04104)

MiniGrid’s default observation is a compact symbolic encoding, not raw pixels. For this project, use `RGBImgPartialObsWrapper` to obtain RGB pixel observations, then `ImgObsWrapper` to keep only the image tensor.

Reference: [MiniGrid wrappers](https://minigrid.farama.org/api/wrapper/)

---

## 5. Core hypothesis

### Main hypothesis

A learned recurrent latent dynamics model can support better sample efficiency than a model-free baseline in early training, even if final performance is lower or less stable.

### Secondary hypotheses

1. **Reconstruction loss may help representation learning early**, but may hurt planning if it forces the latent state to model irrelevant pixels.
2. **Short planning horizons will work better than long ones**, because model error compounds over imagined rollouts.
3. **Stochastic latent states should outperform deterministic-only states** under partial observability.
4. **Reward prediction quality matters more than pixel reconstruction quality** for planning performance.

---

## 6. Environment specification

### MVP environment

```python
env_id = "MiniGrid-FourRooms-v0"
```

FourRooms has a discrete action space of size 7. The meaningful actions for this task are mostly `left`, `right`, and `forward`; `pickup`, `drop`, `toggle`, and `done` are listed but unused in FourRooms.

Reference: [MiniGrid FourRooms environment](https://minigrid.farama.org/environments/minigrid/FourRoomsEnv/)

### Wrappers

```python
import gymnasium as gym
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper

env = gym.make("MiniGrid-FourRooms-v0")
env = RGBImgPartialObsWrapper(env)
env = ImgObsWrapper(env)
```

### Observation

Use RGB partial observation.

Normalize to:

```python
obs = obs.astype("float32") / 255.0
```

Recommended internal size:

```text
64 x 64 x 3
```

Resize if needed.

### Action space

Use the full 7-action space for baseline compatibility.

Optional ablation:

```text
restricted_action_space = {left, right, forward}
```

If bootstrap data collection yields too few successful episodes, it is acceptable to use the restricted 3-action random policy during bootstrap only. If that fallback is used, record it explicitly in the report and still count all bootstrap environment steps toward the world-model sample-efficiency budget.

### Reward

FourRooms gives a success reward based on step count and zero reward for failure; the documented reward is:

```text
1 - 0.9 * step_count / max_steps
```

For model training, predict:

```text
reward_t ∈ R
done_t ∈ {0, 1}
```

### Episode end semantics

Use the Gymnasium step API explicitly:

```python
obs_next, reward, terminated, truncated, info = env.step(action)
```

Store all three episode-end signals:

```text
terminated_t = goal reached / environment terminal condition
truncated_t = episode stopped by time limit
done_t = terminated_t or truncated_t
```

Training and planning semantics:

- `reward_t` is the scalar emitted after taking `action_t`
- `done_t` is the episode-end target used by the world model and planner
- `success_t = 1` iff `terminated_t == 1` and `reward_t > 0`

Do not collapse `terminated` and `truncated` in logged metrics; report them separately when debugging failures.

---

## 7. Model architecture

### 7.1 Overview

```text
obs_t ──► CNN encoder ──► embedding e_t
                         │
action_{t-1} ────────────┤
                         ▼
                  RSSM latent model
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
        reward head   done head   decoder? optional
```

### 7.2 Latent state

Use a simplified **RSSM-style** state:

```text
h_t = deterministic recurrent state
z_t = stochastic latent state
s_t = concat(h_t, z_t)
```

Recommended dimensions:

```yaml
embedding_dim: 256
deterministic_state_dim: 256
stochastic_state_dim: 32
num_stochastic_classes: null  # use Gaussian latent for v1
```

### 7.3 Encoder

CNN encoder:

```text
Input: 64x64x3 RGB
Conv 4x4 stride 2, channels 32
Conv 4x4 stride 2, channels 64
Conv 4x4 stride 2, channels 128
Conv 4x4 stride 2, channels 256
Flatten
Linear -> embedding_dim
```

Use `LayerNorm` or `BatchNorm` only if training is unstable. Start simple.

### 7.4 Recurrent dynamics

Prior:

```text
p(z_t | h_t)
```

Posterior:

```text
q(z_t | h_t, e_t)
```

Transition:

```text
h_t = GRU(h_{t-1}, concat(z_{t-1}, one_hot(action_{t-1})))
```

Gaussian latent:

```text
prior_mean, prior_std = prior_net(h_t)
post_mean, post_std = posterior_net(h_t, e_t)
z_t ~ Normal(post_mean, post_std)
```

Use reparameterization.

Clamp std:

```python
std = softplus(raw_std) + 0.1
```

### 7.4.1 Sequence indexing and initialization

Use transition tuples with explicit alignment:

```text
(obs_t, action_t, reward_t, terminated_t, truncated_t, done_t, obs_{t+1})
```

Training-time convention:

1. Infer posterior `s_t` from `obs_t` and the previous recurrent state.
2. Apply `action_t` in the transition model to form the prior for step `t+1`.
3. Condition on `obs_{t+1}` to infer posterior `s_{t+1}`.
4. Predict `reward_t`, `done_t`, and optional reconstruction of `obs_{t+1}` from `s_{t+1}`.

Sequence-start convention:

- initialize `h_0` and `z_0` to zeros
- use a zero action embedding in place of `action_{-1}`
- never sample a training chunk that crosses an episode boundary
- if padding is needed for batching, pad only within an episode and apply a loss mask so padded steps do not contribute to any loss

### 7.5 Prediction heads

Reward head:

```text
MLP(s_{t+1}) -> scalar reward_t
```

Done head:

```text
MLP(s_{t+1}) -> Bernoulli logit for done_t
```

Optional decoder:

```text
MLP/ConvTranspose(s_{t+1}) -> reconstructed RGB observation obs_{t+1}
```

For v1, include the decoder behind a config flag:

```yaml
use_decoder: true | false
```

---

## 8. Loss function

Total loss:

```text
L = β_reward * L_reward + β_done * L_done + β_kl * max(L_kl, free_nats) + β_recon * L_recon
```

### Reward loss

```text
L_reward = MSE(pred_reward_t, reward_t)
```

Alternative for sparse rewards:

```text
two_head_reward:
  reward_occurrence: BCE
  reward_value_given_success: MSE
```

Do not start there unless MSE fails.

### Done loss

```text
L_done = BCEWithLogits(done_logit_t, done_t)
```

### KL loss

```text
L_kl = KL(q(z_t | h_t, e_t) || p(z_t | h_t))
```

Use free-nats from the start in v1. KL balancing is a later stabilization improvement.

Initial config:

```yaml
beta_reward: 1.0
beta_done: 1.0
beta_kl: 1.0
free_nats: 1.0
```

### Reconstruction loss

If decoder is enabled:

```text
L_recon = MSE(reconstructed_obs_{t+1}, obs_{t+1})
```

If decoder is disabled, set:

```yaml
beta_recon: 0.0
```

Initial config:

```yaml
beta_recon: 1.0
```

Ablate with:

```yaml
beta_recon: 0.0
```

---

## 9. Data collection

### Phase 1: bootstrap dataset

Collect:

```yaml
bootstrap_env_steps: 5000
policy: random_full_action_space
fallback_if_successes_too_low: random_restricted_action_space
min_success_episodes_before_planning: 20
bootstrap_env_step_cap: 20000
```

Use environment-step budgets, not fixed episode counts, so the early comparison points against PPO remain meaningful.

Bootstrap rule:

- start with full-action random data collection
- if the replay buffer contains fewer than `20` successful episodes after `5000` steps, continue collecting with restricted-action random `{left, right, forward}`
- do not make sample-efficiency claims for planner performance before the replay buffer contains at least `20` successful episodes

Store transitions:

```text
obs_t
action_t
reward_t
terminated_t
truncated_t
done_t
obs_{t+1}
episode_id
step_id
```

### Phase 2: mixed dataset

After bootstrap, alternate fixed collection/training rounds:

```yaml
collect_steps_per_iteration: 1000
gradient_updates_per_iteration: 1000
```

Default collection mix:

```text
70% planner policy
30% random exploration
```

This prevents early model errors from collapsing exploration. `train_collect_ratio = 1.0` means one gradient update per newly collected environment step.

### Replay format and splits

Use chunked trajectory sampling:

```yaml
sequence_length: 32
batch_size: 32
```

Sample contiguous sequences, not independent transitions, because the recurrent model needs temporal structure.

Maintain episode-level dataset splits:

```yaml
train_fraction: 0.8
val_fraction: 0.1
test_fraction: 0.1
split_key: episode_id
```

Assign splits by episode id, not by transition, and keep the split fixed as more episodes are collected. Use train episodes for optimization, val episodes for model selection and debugging, and held-out test episodes only for final world-model reporting.

---

## 10. Planner

### MVP planner: CEM over discrete actions

At each real environment step:

1. Encode current observation.
2. Update posterior latent state.
3. Sample candidate action sequences.
4. Roll them forward using the learned prior model.
5. Score imagined returns.
6. Execute the first action from the best sequence.
7. Replan at the next step.

### Planning config

```yaml
planning_horizon: 8
num_candidates: 256
num_elites: 32
cem_iterations: 4
discount: 0.99
```

Because actions are discrete, maintain categorical probabilities over actions per timestep:

```text
π_h ∈ R[horizon, num_actions]
```

CEM loop:

```text
sample action sequences from π
roll out latent dynamics
score by termination-aware discounted reward
select top-k elites
update π toward elite action frequencies
```

### Score function

```text
done_prob_t = sigmoid(pred_done_logit_t)
alive_0 = 1
alive_{t+1} = alive_t * (1 - done_prob_t)
score = Σ_t γ^t * alive_t * predicted_reward_t
```

This makes the planner termination-aware and prevents CEM from exploiting trajectories that unrealistically continue after predicted episode end.

Optional later refinement:

```text
score += λ * predicted_success_probability
score -= μ * predicted_done_probability_before_reward
```

Keep v1 simple: use only discounted reward with the alive-mask above.

---

## 11. Baselines

### Baseline 1: random policy

Measure:

```text
success_rate
mean_return
mean_episode_length
```

### Baseline 2: PPO

Use Stable-Baselines3 PPO with a custom CNN feature extractor. MiniGrid’s own training tutorial shows PPO training with Stable-Baselines3 and notes that a custom feature extractor is needed because the default CNN architecture does not directly support MiniGrid’s observation space.

Reference: [MiniGrid training tutorial](https://minigrid.farama.org/content/training/)

Compare PPO and world model under equal environment steps:

```yaml
env_steps:
  - 10_000
  - 25_000
  - 50_000
  - 100_000
```

### Comparison protocol

Use the same wrapped observation setup for PPO and the world-model agent unless an experiment explicitly states otherwise.

Budget accounting:

- count every environment interaction used for world-model data collection toward the world-model budget, including bootstrap random data and later planner-driven data
- do not count offline gradient updates toward environment-step budgets
- do not count evaluation episodes toward training budgets

Checkpointing protocol at budget `B`:

1. PPO is trained for exactly `B` environment steps, then evaluated.
2. The world-model pipeline is allowed to collect exactly `B` environment steps in total, updating the model online according to Section 9, then evaluated.
3. Report the latest checkpoint at budget `B`, not the best checkpoint seen so far.
4. Use the same seeds and the same number of evaluation episodes for both methods.

---

## 12. Evaluation metrics

### Agent metrics

```yaml
success_rate: fraction of episodes reaching goal
mean_return: average episodic return
median_return: robust episodic return
mean_episode_length: average steps per episode
env_steps_to_80_percent_success: sample efficiency metric
```

### World model metrics

```yaml
reward_mse: reward prediction error
done_bce: termination prediction error
kl_loss: posterior-prior divergence
reconstruction_mse: if decoder enabled
open_loop_reward_error_h1_h5_h10: reward rollout error over horizons
open_loop_done_accuracy_h1_h5_h10: done prediction accuracy over horizons
```

World-model metrics must be reported on held-out validation or test episodes, never on the training replay used for optimization. For final tables and plots, prefer the held-out test split.

### Planning metrics

```yaml
imagined_return_vs_real_return_correlation
planner_action_entropy
model_rollout_horizon_sensitivity
```

---

## 13. Experiment matrix

### MVP experiments

| ID | Model | Decoder | Latent | Horizon | Actions | Purpose |
|---:|---|---:|---:|---:|---|---|
| E0 | Random | n/a | n/a | n/a | 7 | lower bound |
| E1 | PPO | n/a | n/a | n/a | 7 | model-free baseline |
| E2 | World model | yes | 32 | 8 | 7 | default model |
| E3 | World model | no | 32 | 8 | 7 | test reconstruction value |
| E4 | World model | yes | 16 | 8 | 7 | latent bottleneck |
| E5 | World model | yes | 64 | 8 | 7 | larger latent |
| E6 | World model | yes | 32 | 4 | 7 | short planning |
| E7 | World model | yes | 32 | 16 | 7 | long planning |

### Extension experiments

| ID | Environment | Purpose |
|---:|---|---|
| X1 | DoorKey | test object interaction |
| X2 | LockedRoom | test longer-horizon partial observability |
| X3 | DynamicObstacles | test non-stationary local hazards |
| X4 | FourRooms larger/custom | test layout generalization |

---

## 14. Expected deliverables

### Code deliverables

```text
minidreamer/
  configs/
    fourrooms_world_model.yaml
    fourrooms_ppo.yaml
  src/
    envs/
      make_env.py
    data/
      replay_buffer.py
      collect_random.py
    models/
      encoder.py
      rssm.py
      heads.py
      decoder.py
      world_model.py
    planning/
      cem.py
      evaluate_planner.py
    baselines/
      train_ppo.py
    train_world_model.py
    evaluate.py
  scripts/
    collect_random.sh
    train_world_model.sh
    eval_planner.sh
    train_ppo.sh
  notebooks/
    rollout_debug.ipynb
    results_analysis.ipynb
  tests/
    test_env.py
    test_replay_buffer.py
    test_rssm_shapes.py
    test_cem_planner.py
```

### Research deliverables

```text
README.md
results.md
plots/
  learning_curves.png
  success_rate_vs_env_steps.png
  model_error_vs_rollout_horizon.png
  reconstruction_examples.png
  imagined_vs_real_rollouts.png
```

### Minimum publishable artifact

A short report with:

1. Problem statement
2. Method
3. Environment setup
4. Baselines
5. Main learning curves
6. Ablations
7. Failure cases
8. Next steps

---

## 15. Milestones

### Milestone 1: environment and data pipeline

Acceptance criteria:

- Can create `MiniGrid-FourRooms-v0`
- Can wrap it into RGB-only observation mode
- Can collect and save bootstrap trajectories with explicit `terminated`, `truncated`, and `done` flags
- Can reload trajectory chunks for sequence training
- Train/val/test episode splits are reproducible
- Shape tests pass

### Milestone 2: world model training

Acceptance criteria:

- RSSM forward pass works on sequence batches
- Reward, done, KL, and optional reconstruction losses train without NaNs
- One-step reward/done prediction beats trivial constant predictor on held-out validation episodes
- Model checkpointing works

### Milestone 3: open-loop model evaluation

Acceptance criteria:

- Can visualize real vs. reconstructed observations
- Can roll model forward for 1, 5, and 10 imagined steps
- Can report reward and done prediction error by horizon on held-out episodes

### Milestone 4: CEM planner

Acceptance criteria:

- Planner can choose actions from latent state
- Planner runs online in the environment
- Planner scoring uses termination-aware reward masking
- Success rate beats random policy over 100 evaluation episodes

### Milestone 5: baseline comparison

Acceptance criteria:

- PPO baseline runs on same observation setup
- World model and PPO are compared at fixed environment-step budgets, with bootstrap data counted toward the world-model budget
- At least 3 seeds per method

### Milestone 6: ablations and report

Acceptance criteria:

- Run decoder/no-decoder ablation
- Run at least 2 planning horizons
- Run at least 2 latent sizes
- Produce final plots and written analysis

---

## 16. Suggested default config

```yaml
project:
  name: minidreamer-fourrooms
  seed: 0

env:
  id: MiniGrid-FourRooms-v0
  rgb_partial_obs: true
  image_only: true
  resize: [64, 64]
  normalize_obs: true
  action_space: full

replay:
  capacity_episodes: 5000
  sequence_length: 32
  batch_size: 32
  train_fraction: 0.8
  val_fraction: 0.1
  test_fraction: 0.1
  split_key: episode_id

collection:
  bootstrap_env_steps: 5000
  bootstrap_success_threshold: 20
  bootstrap_fallback_policy: restricted_random_3_actions
  bootstrap_env_step_cap: 20000
  collect_steps_per_iteration: 1000
  train_collect_ratio: 1.0
  random_action_fraction_after_planner: 0.3

model:
  embedding_dim: 256
  deter_dim: 256
  stoch_dim: 32
  hidden_dim: 256
  use_decoder: true
  min_std: 0.1

training:
  optimizer: adam
  lr: 0.0003
  grad_clip_norm: 100.0
  train_steps: 100000
  beta_kl: 1.0
  free_nats: 1.0
  beta_recon: 1.0
  beta_reward: 1.0
  beta_done: 1.0

planner:
  type: discrete_cem
  horizon: 8
  candidates: 256
  elites: 32
  iterations: 4
  discount: 0.99
  use_done_mask: true

evaluation:
  episodes: 100
  seeds: [0, 1, 2]
  eval_every_env_steps: 10000
```

---

## 17. Acceptance criteria for v1

The project is successful if:

1. The world model trains stably for at least 3 seeds.
2. The CEM planner beats random policy on `MiniGrid-FourRooms-v0`.
3. The report shows learning curves for world-model planner, PPO, and random.
4. The report includes at least one ablation showing whether reconstruction helps.
5. The repo can reproduce the main result from a clean config file and fixed environment-step comparison protocol.

A strong v1 result would be:

```text
world_model_success_rate > random_success_rate
```

An excellent v1 result would be:

```text
world_model reaches useful success rate with fewer env steps than PPO
```

Do not require the world model to beat PPO asymptotically. For a first project, sample efficiency and interpretable failure analysis are more important.

---

## 18. Main risks

### Risk 1: sparse reward makes reward model hard to train

Mitigations:

- start with random + heuristic exploratory data
- add goal-reaching trajectories if random rarely succeeds
- optionally train first on `MiniGrid-Empty-*`
- use success classification in addition to reward regression

### Risk 2: model learns visual reconstruction but not controllable dynamics

Mitigations:

- ablate decoder
- track reward/done prediction separately from reconstruction
- evaluate imagined-vs-real return correlation

### Risk 3: CEM planner exploits model errors

Mitigations:

- short planning horizon
- replan every step
- penalize high predicted uncertainty if using ensemble later
- mix random exploration into data collection

### Risk 4: partial observability hurts Markov assumptions

Mitigations:

- keep recurrent state
- compare deterministic-only vs. stochastic recurrent latent
- optionally add frame stacking as a diagnostic, not as the main solution

---

## 19. Recommended implementation order

1. Implement environment wrapper and trajectory collection.
2. Implement replay buffer with sequence sampling.
3. Implement encoder + RSSM + reward/done heads.
4. Train model on random trajectories.
5. Add decoder and visualization.
6. Add open-loop rollout diagnostics.
7. Implement discrete CEM planner.
8. Evaluate against random.
9. Add PPO baseline.
10. Run ablations.

The key design constraint: **do not optimize for final score first**. Optimize for observability: diagnostics, rollout plots, prediction errors, and failure cases. That will make this a research project instead of just another RL training script.
