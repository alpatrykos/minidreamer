# Experimental Results

> **Status & Scope:** All `MiniGrid-FourRooms-v0` runs reported below use **`seed=0`** (single seed); multi-seed confirmation (`seeds 0, 1, 2`) is pending. All evaluations use clean policies (`random_action_fraction=0.0`) on the Full-7 MiniGrid action space (`64×64` egocentric RGB observations) unless explicitly marked as `Nav-3`. The original frozen reference run remains untouched under `artifacts/world_model/`.

---

## 1. Apples-to-Apples Headline Comparison (`MiniGrid-FourRooms-v0`, Full-7)

| Method | Training Env Steps | Eval Episodes (Seeds) | Win Rate | Mean Return | `goal_visible` | `succ \| goal_visible` | Inference Latency (`ms/ep`) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Random Policy | `0` | `100` (`0..99`) | `3.0%` (`3/100`) | `0.021` | — | — | — |
| Frozen Baseline WM + CEM (`world_model_latest.pt`) | `100,004` | `100` (`0..99`) | `4.0%` (`4/100`) | `0.034` | — | — | — |
| Exp 3 Offline WM (`@5k`) + CEM (`discount=0.85`) | `100,004` *(frozen replay)* | `50` (`0..49`) | `14.0%` (`7/50`) | `0.080` | `40.0%` (`20/50`) | `35.0%` (`7/20`) | `11,850` *(total, MPS)* |
| PPO Baseline (`ppo_latest.zip`) | `100,000` | `100` (`0..99`) | `14.0%` (`14/100`) | `0.134` | — | — | — |
| **Online MiniDreamer `100k` Latest (`dreamer_latest.pt`, Stoch)** | **`100,085`** | **`100` (`0..99`)** | **`30.0%` (`30/100`)** | **`0.221`** | **`55.0%` (`55/100`)** | **`54.5%` (`30/55`)** | **`113.4`** *(CUDA)* |
| **Online MiniDreamer `100k` Latest (`dreamer_latest.pt`, Greedy)** | **`100,085`** | **`100` (`0..99`)** | **`28.0%` (`28/100`)** | **`0.217`** | **`56.0%` (`56/100`)** | **`50.0%` (`28/56`)** | **`102.3`** *(CUDA)* |
| *Online MiniDreamer `95.2k` Best (`dreamer_best.pt`, Greedy)* | *`95,228`* | *`100` (`0..99`)* | ***`35.0%` (`35/100`)*** | ***`0.247`*** | *`57.0%` (`57/100`)* | ***`61.4%` (`35/57`)*** | *`~102`* |
| *Online MiniDreamer `95.2k` Best (`dreamer_best.pt`, Stoch)* | *`95,228`* | *`100` (`0..99`)* | *`29.0%` (`29/100`)* | *`0.205`* | *`57.0%` (`57/100`)* | *`50.9%` (`29/57`)* | *`~113`* |

- Online MiniDreamer (`100k` latest) **more than doubles** both `100k` PPO (`14%`) and Exp 3 CEM (`14%`), achieves **7.5×** the Frozen Baseline (`4%`), and **10×** Random (`3%`).
- On the same MPS hardware in offline Check A (Section 3), the latent Actor-Critic runs **20–27× faster** per episode than CEM (`432–584 ms/ep` total vs. `11,850 ms/ep`), and **`~102–113 ms/ep`** on RTX 4090 CUDA.

![MiniGrid-FourRooms-v0 Method Comparison](plots/dreamer_method_comparison.png)

---

## 2. World-Model Diagnosis & Offline Ablation Chain (`Exp 1 → Exp 1b → Exp 2 → Exp 3`)

All offline ablations were trained strictly read-only on the frozen baseline replay (`1,022` episodes, `100,004` env steps; `819` train / `116` val / `87` test; `42` total wins: `36` train / `2` val / `4` test; `seed=0`) and evaluated with the unified diagnostic suite in `src/minidreamer/diagnostics.py`.

### Held-Out `test` Split Progression

| Experiment & Key Intervention | Updates | `recon_mse` | Open-Loop `h1/h5/h10` MSE | `active_stoch_dims` (`raw_kl`) | `decoder_green_excess` *(true `0.6435`)* | `zero_r` Mean *(test)* | `pos_r` Mean *(true `0.6805`)* | `term` Recall `@0.5` | `k=1` Near-Goal Oracle |
|:---|---:|---:|:---|---:|---:|---:|---:|---:|---:|
| Frozen Baseline (`beta_recon=1.0`, online) | `99,017`\* | `0.00991` | `0.0132 / 0.0214 / 0.0269` | `1` (`0.889`) | `0.00145` | `+0.00203` | `0.00077` | `0.00` | `0/6` |
| **Exp 1** (`beta_recon=100.0`) | `10,000` | `0.00099` | `0.0019 / 0.0047 / 0.0080` | `3` (`0.734`) | `0.00089` | `-0.00038` | `-0.00012` | `0.00` | `1/6` |
| **Exp 1b** (`beta_recon=6144.0`, pixel-sum) | `3,000` | `0.00059` | `0.0103 / 0.0317 / 0.0408` | `4` (`2.460`) | `0.00041` | `+0.00181` | `0.00583` | `0.00` | `4/6` *(noise)* |
| **Exp 2** (`chroma=50`, `pos_frac=0.25`, `done=term`, `done_pos=20`, `beta_rew=50`, `rew_pos=10`) | `3,000` | `0.00433` | `0.0080 / 0.0170 / 0.0226` | `3` (`0.913`) | **`0.5136`** | `+0.00267` *(`+0.0127` live med)* | **`0.5680`** | **`1.00`** | **`6/6`** *(all r1)* |
| **Exp 3** (Exp 2 + `reward_pos_weight=1.0` unbiased) | `5,000` | `0.00252` | `0.0042 / 0.0097 / 0.0143` | **`4`** (`0.790`) | **`0.5200`** | **`+0.00054`** *(`+0.0057` live med)* | **`0.5103`** | **`1.00`** | **`6/6`** *(all r1)* |

*(Copy-last-frame persistence baseline on `test`: `h1 = 0.0222`, `h5 = 0.0424`, `h10 = 0.0480`. Exp 3 beats persistence by `5.3× / 4.4× / 3.4×` while preserving the green goal tile. \*Frozen Baseline checkpoint metadata recorded `10,000` updates for the resumed segment only due to the pre-fix resume counter bug; true cumulative updates from `train.log` + `resume_train.log` = `89,017 + 10,000 = 99,017`.)*

### Root-Cause Findings Along the Chain

1. **Goal-blindness is a `~600:1` spatial/color rarity bottleneck, not global `beta_recon` scale (`Exp 1 → Exp 1b`):**
   - Increasing `beta_recon` from `1 → 100` (`Exp 1`) cut overall `recon_mse` by `10×` (`0.00991 → 0.00099`), and scaling to exact pixel-sum Gaussian NLL `beta_recon = 6144` (`Exp 1b`) cut `recon_mse` by `18×` (`0.00059`) and broke `raw_kl` out of `free_nats` (`2.46` nats, `4` active dims)—yet **still completely erased the green goal tile** (`decoder_green_excess = 0.00041`) while degrading open-loop rollout MSE by `3×`.
   - Pixel-level inspection in `Exp 1b` showed `nongoal_mse = 0.00013` vs. `goal_mse = 0.12951` (**`1,000×` gap**), whereas the 4× smaller red agent triangle was reconstructed at `98.3%` fidelity because it sits at a fixed screen coordinate. The green goal appears in only `~8.4%` of frames across 49 spatial tile coordinates (`~0.17%` prevalence per pixel location).
2. **Domain-general chroma weighting + positive oversampling + terminated-only `done` fixed representation and calibration (`Exp 2`):**
   - Adding `recon_chroma_weight=50.0` (weighting pixels by `max(R,G,B) - min(R,G,B)`), randomized-offset `positive_sequence_fraction=0.25`, and `done_target="terminated"` (`done_pos_weight=20.0`) passed all 5 offline criteria: `decoder_green_excess` jumped **>350×** (`0.00145 → 0.5136`), `pos_r` rose to `0.5680` (`rew_mse_ratio = 0.531`, `h1 ret_corr = +0.764`), `terminated recall@0.5` hit `1.00` (`trunc p(done) = 1.5e-8`, `done=F FPR = 0.00048`), and the `k=1` near-goal oracle jumped from **`0/6 → 6/6`** (all rank 1).
3. **Causal visual grounding confirmed via green-goal counterfactual (`Exp 2` & `Exp 3`):**
   - Painting all green goal pixels gray (`G := R`) across the prefix of all `6` held-out winning episodes collapses predictions completely:
     - **`Exp 2 @ 3k`:** `k=1` oracle drops `6/6 → 0/6`, predicted goal reward drops `0.5272 → -0.0010` (`-100.2%`), and `p(done)` drops `0.9998 → 0.0000`.
     - **`Exp 3 @ 5k`:** predicted goal reward drops `0.4409 → 0.0021` (**`-99.5%`**) and `p(done)` drops `0.99954 → 8.28e-10` (**`~1.2 × 10^9×` drop**).
4. **MPC procrastination & the `discount=0.85` fix (`Exp 2` live probe):**
   - Despite passing all offline diagnostics, `Exp 2 @ 3k` Full-7 CEM at `discount=0.99` scored only `2/100` (`2.0%`, `79.5%` no-ops, `71.9%` `drop`) and matched `gt_a0` on only `2/6` (`33%`) episodes at `k=1` with `h=8`. Because `reward_pos_weight=10.0` + `25%` oversampling biased non-goal rewards to `+0.0127/step` and open-loop rollouts drifted toward the higher mean positive reward by `t=7`, CEM tail-loaded no-ops (`[1,5,6,5,5,5,0,2]`) and stalled right in front of the goal.
   - **Zero-retrain `discount=0.85` probe:** Changing only `discount: 0.99 → 0.85` fixed `k=1` `h=8` CEM `gt_a0` matching to **`6/6` (`100%`)** for both Full-7 and Nav-3, and lifted 50-episode Nav-3 Masked CEM from `4/50` (`8.0%`, return `0.071`) to **`7/50` (`14.0%`, return `0.102`)** with goal-visible conversion jumping `23.5% → 43.8%`.
5. **Removing `reward_pos_weight` cured Full-7 no-op collapse (`Exp 3 @ 5k`):**
   - Setting `reward_pos_weight: 10.0 → 1.0` cut test `zero_r` mean by `4.9×` (`+0.00267 → +0.00054`) and improved `rew_mse_ratio` (`0.531 → 0.340`) and `h1` return correlation (`+0.764 → +0.830`).
   - In live 50-episode evaluation (`seeds 0..49`, `discount=0.85`), unmasked Full-7 no-ops dropped **`8.2×`** (`79.5% → 9.65%`; `drop: 71.9% → 2.74%`), unseen `forward` jumped `95×` (`0.68% → 64.6%`), and unmasked Full-7 CEM jumped from `0/50` (`0%`) to **`7/50` (`14.0%`, matching `100k` PPO without action masking)**.

![World-Model Visual Grounding and 5-Step Open-Loop Dreams](plots/reconstruction_examples.png)

---

## 3. Latent Actor-Critic Verification (`Check A` & `Check B`)

Before launching the `100k` GPU run, the latent `DiscreteActor` + EMA `ValueCritic` (`horizon=15`, `lambda_=0.95`, `unimix=0.01`, DreamerV3-style return normalization, strict world-model stop-grad) was verified in two local MPS experiments (`src/train_dreamer.py`):

### Check A: Offline Actor-Critic on Frozen `Exp 3 @ 5k` World Model (`MiniGrid-FourRooms-v0`, Full-7, 50 eps `0..49`)

| Policy / Checkpoint | Win Rate | Mean Return | `goal_visible` | `succ \| goal_visible` | Total `ms/ep` (MPS) | Speedup vs. CEM |
|:---|---:|---:|---:|---:|---:|---:|
| Exp 3 @ 5k CEM (`discount=0.85`, reference) | `14.0%` (`7/50`) | `0.080` | `40.0%` (`20/50`) | `35.0%` (`7/20`) | `11,850.0` | `1.0×` |
| **Offline AC @ 500 upd (Stochastic)** | **`14.0%` (`7/50`)** | **`0.075`** | `42.0%` (`21/50`) | **`33.3%`** | **`584.3`** *(`536.8` inf)* | **`20.3×`** |
| Offline AC @ 500 upd (Greedy) | `6.0%` (`3/50`) | `0.040` | `36.0%` (`18/50`) | `16.7%` | `432.4` | `27.4×` |
| Offline AC @ 1,000 upd (Stochastic) | `10.0%` (`5/50`) | `0.070` | `46.0%` (`23/50`) | `21.7%` | `560.3` *(`515.3` inf)* | `21.1×` |
| Offline AC @ 1,000 upd (Greedy) | `2.0%` (`1/50`) | `0.011` | `36.0%` (`18/50`) | `5.6%` | `472.2` | `25.1×` |

- Offline AC matched Exp 3 CEM's `14%` win rate in 500 updates at **`20.3×` the speed**. Between updates `500 → 1,000`, `imagined_return_mean` drifted `0.234 → 0.388` while live success declined (`14% → 10%`), confirming classic offline world-model exploitation and motivating closed-loop online training.

### Check B: Online MiniDreamer on `MiniGrid-Empty-8x8-v0` (Full-7, MPS, 20 Clean Eps `0..19`)

| Env Steps | WM / AC Updates | Stochastic Win Rate | Mean Return | `goal_visible` | `succ \| goal_visible` |
|---:|---:|---:|---:|---:|---:|
| `2,088` | `300 / 100` | `0.0%` (`0/20`) | `0.000` | `35%` (`7/20`) | `0.0%` |
| `3,112` | `500 / 300` | `0.0%` (`0/20`) | `0.000` | `5%` (`1/20`) | `0.0%` |
| `4,178` | `700 / 500` | `75.0%` (`15/20`) | `0.438` | `100%` (`20/20`) | `75.0%` |
| **`5,252`** | **`900 / 700`** | **`80.0%` (`16/20`)** | **`0.431`** | **`95%` (`19/20`)** | **`84.2%`** |

- Completed in `556.0 s` (`9.3 min`) on MPS with zero NaNs, `91.0%` navigation actions (`forward=79.4%`, `left=8.0%`, `right=3.6%`), and all 4 no-ops suppressed to `1.6%–3.1%`.

---

## 4. Online `100k` MiniDreamer on `MiniGrid-FourRooms-v0` (RunPod RTX 4090, `seed=0`)

Config: `configs/dreamer/fourrooms_dreamer.yaml` (`binary_reward_target: true`, `beta_recon: 100.0`, `recon_chroma_weight: 50.0`, `done_target: terminated`, `done_pos_weight: 20.0`, `positive_sequence_fraction: 0.25`, `horizon: 15`, `discount: 0.99`, `lambda_: 0.95`, `imagine_batch_size: 512`, `unimix: 0.01`, `seed: 0`).

### Hardware, Throughput & Cost

| Metric | Value |
|:---|:---|
| Hardware | `1× NVIDIA GeForce RTX 4090` (RunPod SECURE Cloud, `$0.89 / hr`) |
| Total Pod Wall-Clock (Create → Terminate) | `62.4 min` (`3,746.6 s`; Python training + final eval = `55.3 min` / `3,315.2 s`) |
| **Estimated Total GPU Cost** | **`$0.93`** (`$0.9263`) |
| Joint WM+AC Throughput | **`6.98 updates/sec`** average across `19,500` joint updates (`9.94 ups` during 500-update WM warmup) |
| Total Gradient Updates | `20,000` WM updates (`500` warmup + `19,500` joint), `19,500` AC updates |
| Final Replay Growth | `11/205` (`5.4%`) post-bootstrap → **`254/1,169` (`21.7%`)** wins (`23×` increase in winning episodes) |
| Final World-Model Losses (`upd 20,000`) | `wm_loss = 1.190`, `recon_loss = 0.00157`, `reward_loss = 2.63e-6`, `done_loss = 7.12e-5`, `kl_loss = 1.033` |

### Key Learning-Curve Milestones (`20k → 100k` Env Steps)

*(Bootstrap used random collection + 3-action fallback up to the `20,000`-step cap, yielding `11/205` replay wins at `20,017` steps. Scheduled evals used `50` clean episodes; final eval at `100,085` steps used `100` clean episodes. `succ | goal_never_visible = 0.0%` in every row.)*

| Env Steps | Eval Eps | WM / AC Updates | Replay Wins | Stoch Win | Stoch Ret | Stoch `s\|gvis` | Greedy Win | Greedy Ret | Greedy `s\|gvis` | Stoch / Greedy No-Op % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20,017` | `50` | `750 / 250` | `11 / 205` | `20.0%` (`10`) | `0.149` | `41.7%` | `6.0%` (`3`) | `0.057` | `20.0%` | `17.5%` / `0.0%` |
| `25,318` | `50` | `2,000 / 1,500` | `23 / 266` | `14.0%` (`7`) | `0.099` | `31.8%` | `12.0%` (`6`) | `0.103` | `40.0%` | `34.9%` / `18.4%` |
| `50,269` | `50` | `8,000 / 7,500` | `86 / 554` | `32.0%` (`16`) | `0.215` | `55.2%` | `26.0%` (`13`) | `0.212` | `56.5%` | `28.9%` / `7.1%` |
| `75,275` | `50` | `14,000 / 13,500` | `158 / 853` | `36.0%` (`18`) | `0.255` | `69.2%` | `34.0%` (`17`) | `0.276` | `60.7%` | `28.4%` / `13.2%` |
| `95,228` *(best 50-ep)* | `50` | `18,750 / 18,250` | `237 / 1,110` | `38.0%` (`19`) | `0.262` | `59.4%` | **`40.0%` (`20`)** | **`0.286`** | **`69.0%`** | `22.2%` / `12.0%` |
| **`100,085` (FINAL)** | **`100`** | **`20,000 / 19,500`** | **`254 / 1,169`** | **`30.0%` (`30`)** | **`0.221`** | **`54.5%`** | **`28.0%` (`28`)** | **`0.217`** | **`50.0%`** | **`23.1%` / `12.5%`** |

- Re-evaluating the peak checkpoint (`dreamer_best.pt`, `95,228` steps) on the full `100` clean episodes (`seeds 0..99`) yields **`35.0%` (`35/100`) greedy** (`mean_return = 0.247`, `succ | goal_visible = 61.4%` = `35/57`) and **`29.0%` (`29/100`) stochastic** (`mean_return = 0.205`, `succ | goal_visible = 50.9%` = `29/57`).
- After an early no-op spike around `30.5k` steps (`52.7%` stoch / `56.6%` greedy no-ops), online positive feedback suppressed greedy no-ops to `7.1%–13.7%` across `50k–100k` (`87.5%` active movement at `100k`: `left=28.7%`, `right=28.7%`, `forward=30.0%`).

![Online MiniDreamer FourRooms Learning Curve](plots/dreamer_fourrooms_learning_curve.png)

### Honest Limitations & Remaining Bottlenecks

1. **Single Seed (`seed=0`):** All `FourRooms` runs above are `seed=0` only; multi-seed variance (`seeds 0, 1, 2`) has not yet been measured.
2. **`~44%–45%` Unseen-Room Exploration Ceiling:** `goal_visible_rate` plateaued at `55%–57%` (`43–45/100` episodes never see the goal, with `0.0%` wins when unseen). With sparse extrinsic rewards, a 15-step imagination horizon, and mild entropy regularization (`0.003`), the policy lacks an intrinsic novelty/disagreement signal (e.g., Plan2Explore) to systematically explore unseen rooms.
3. **Late-Stage Constant-LR Oscillation & Unconverged Horizon:** `dreamer_best.pt` (`95.2k`) scored `35%` greedy vs. `28%` greedy at `dreamer_latest.pt` (`100.1k`)—characteristic constant-LR actor-critic variance on a non-stationary world model. Meanwhile, replay win accumulation (`211 → 254` in the last `10k` steps) and `wm_loss` were still improving at `100k`, indicating longer runs (`200k–300k` steps) plus LR decay or EMA actor weights should push performance higher.

---

## 5. Frozen Reference Baseline (`seed=0`, Historical Record)

The original PlaNet-style world-model baseline completed on `2026-04-21` on Apple Silicon (`mps`) and remains frozen as the reference artifact under `artifacts/world_model/` (`configs/fourrooms_world_model.yaml`).

- **Training Setup:** `device=mps`, target `100,000` env steps, realized `100,004` env steps, `99,017` cumulative gradient updates (`89,017` pre-resume + `10,000` resumed; checkpoint metadata recorded `10,000` due to the resume counter bug).
- **Frozen Replay (`artifacts/world_model/replay/`):** `1,022` episodes, `42` success episodes, `819 / 116 / 87` train/val/test split.
- **Completed PPO Baseline (`artifacts/ppo/metrics/run_summary.json`, `100,000` env steps, `100` eval eps):**
  - Success rate: `0.14` (`14/100`), mean return: `0.1336`, median return: `0.0`, return std: `0.3313`, mean episode length: `86.71`.
- **Canonical Clean Final Planner Evaluation (`artifacts/world_model/metrics/planner_eval_latest_clean.json`, `100` planner + `100` random eps):**
  - Planner: success rate `0.04` (`4/100`), mean return `0.03415`, median return `0.0`, mean episode length `96.65`, action entropy `0.9142`.
  - Random: success rate `0.03` (`3/100`), mean return `0.02073`, mean episode length `98.03`.
- **Legacy Scheduled Eval (`97,124` env steps, pre-noise-fix provenance):**
  - Planner: success `0.10`, mean return `0.0568`, mean length `94.8`, entropy `0.6569`; Random: `0.0`.
  - Held-out world model: reward MSE `1.98e-6`, done BCE `0.1808`, KL loss `0.8996`, recon MSE `0.0109`; open-loop done accuracy `@1/@5/@10`: `0.9880 / 0.9960 / 0.9973`; open-loop reward error `@1/@5/@10`: `1.98e-6 / 1.83e-6 / 1.69e-6`.
- **Small-Sample Final World-Model Diagnostics (`world_model_latest.pt`, `5` held-out eps):**
  - Reward MSE `4.95e-6`, done BCE `0.1513`, KL `0.8833`, recon MSE `0.0096`; open-loop done acc `@1/@5/@10`: `0.9880 / 0.9971 / 0.9978`; open-loop reward error `@1/@5/@10`: `4.98e-6 / 5.09e-6 / 5.12e-6`.
- **Operational Notes:** The initial run paused near `90,021` env steps under disk pressure and was resumed cleanly from `artifacts/world_model/checkpoints/world_model_env_steps_90021.pt`. The scheduled eval row in `eval_metrics.jsonl` and planner block in `final_eval_latest.json` predated the evaluation-noise fix; `planner_eval_latest_clean.json` is the canonical baseline result.

---

## 6. Tracked Figures & Artifact Paths

- **New MiniDreamer & World-Model Grounding Plots** (generated by `scripts/generate_dreamer_plots.py`):
  - [plots/dreamer_fourrooms_learning_curve.png](plots/dreamer_fourrooms_learning_curve.png)
  - [plots/dreamer_method_comparison.png](plots/dreamer_method_comparison.png)
  - [plots/reconstruction_examples.png](plots/reconstruction_examples.png)
- **Frozen Baseline Plots** (generated by `scripts/generate_results_plots.py`):
  - [plots/learning_curves.png](plots/learning_curves.png)
  - [plots/success_rate_vs_env_steps.png](plots/success_rate_vs_env_steps.png)
  - [plots/model_error_vs_rollout_horizon.png](plots/model_error_vs_rollout_horizon.png)
- **Local Gitignored Artifacts:**
  - Frozen baseline: `artifacts/world_model/` (`checkpoints/world_model_latest.pt`, `metrics/planner_eval_latest_clean.json`, `replay/`)
  - PPO baseline: `artifacts/ppo/` (`checkpoints/ppo_latest.zip`, `metrics/run_summary.json`)
  - Online `100k` MiniDreamer (RunPod RTX 4090): `artifacts/dreamer_fourrooms_runpod/dreamer-fourrooms-100k-20261203T115127Z/`
