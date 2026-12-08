# Experimental Results

> **Status & Scope:** All evaluations use clean policies (`random_action_fraction=0.0`) on `MiniGrid-FourRooms-v0` Full-7 actions (`64×64` egocentric RGB, native `max_steps=100`) unless explicitly marked `Nav-3`, `Empty-8x8`, or `DoorKey` (Section 13). Splits and seed counts are always separated explicitly: standard `N=100` (`seeds 0..99`), mid-run `N=50` (`seeds 0..49`), and shared validation `N=200` (`seeds 100..299`, `N=600` pooled episodes across 3 training seeds). Multi-seed confirmation covers **`3` training seeds (`0, 1, 2`)** for **Exp 5B-2**, **Exp 5B-1**, and **Exp 4b**, and **`2` training seeds (`0, 1`)** for the 100k Dreamer Baseline (`baseline_seed2` pending). Primary comparisons use **per-seed outcomes and `mean ± sample SD (ddof=1)` across training seeds**; within-checkpoint episode-level paired McNemar tests in detailed tables evaluate fixed checkpoints across `N=600` episodes and do **not** establish across-seed statistical significance over `n=3` training seeds. Raw per-seed held-out metrics are committed in [results/heldout_summary.json](results/heldout_summary.json), and trained checkpoints are published at `https://huggingface.co/PatrykT/minidreamer`. The original frozen reference run remains untouched under `artifacts/world_model/`.
>
> **Scope & Baseline Caveats:** PPO (`14.0%`) is a single untuned, memoryless `100k` baseline on a partially observable task. FourRooms-specific world-model settings (`recon_chroma_weight=50`, `beta_recon=100`, `done_pos_weight=20`, `positive_sequence_fraction=0.25`, `binary_reward_target=true`, and restricted-action bootstrap fallback) were carried forward from `Exp 2/3` and have not yet been re-ablated on `Exp 5B-2` in isolation; the combined recipe is now tested on DoorKey in Section 13, with the forced bootstrap collection-policy substitution.

---

## 1. Apples-to-Apples Headline Comparison (`MiniGrid-FourRooms-v0`, Full-7)

### 1A. Multi-Seed Validation Evaluation (`N=200`, `seeds 100..299`, Standalone `task_actor_critic`)

*(Values report per-seed outcomes and `mean ± sample SD (ddof=1)` across training seeds; all checkpoints evaluated identically on CPU with `weights_only=True` and deterministic RSSM posterior `sample=False`. See Sections 6, 8, and 9 for detailed tables including within-checkpoint episode-level paired McNemar checks across fixed checkpoints, which are not across-seed significance tests.)*

| Method (`100k` Online MiniDreamer) | Training Seeds | Per-Seed Win Rate (`s0 / s1 / s2`) | Held-Out `N=200` Mean ± SD | Held-Out Mean Return | `goal_visible` | `succ \| goal_visible` | Notes |
|:---|---:|:---|---:|---:|---:|---:|:---|
| **Exp 5B-2 (RMSNorm + SiLU + Two-Hot) — `latest` / `best` Greedy** | **`3` (`0, 1, 2`)** | **`69.0 / 71.5 / 69.5%`** | **`70.00% ± 1.32%`** | **`0.4944 ± 0.0136`** | **`73.3%`** | **`95.5%`** | `+6.67 pp` vs 5B-1 `latest`; `10.7×` tighter SD; `3/3 best == latest` |
| **Exp 5B-2 (RMSNorm + SiLU + Two-Hot) — `latest` / `best` Stoch** | **`3` (`0, 1, 2`)** | **`74.5 / 76.0 / 71.5%`** | **`74.00% ± 2.29%`** | **`0.5023 ± 0.0149`** | **`77.8%`** | **`95.1%`** | `+7.83 pp` vs 5B-1 `latest`; `3/3 best == latest` |
| **Exp 5B-1 Discrete `32×32` — `latest` Greedy** | **`3` (`0, 1, 2`)** | `79.0 / 51.5 / 59.5%` | `63.33% ± 14.15%` | `0.4732 ± 0.0666` | `68.7%` | `92.0%` | `+16.17 pp` vs 4b (`2.53×` params: `15.51M` vs `6.12M`; wide SD) |
| **Exp 5B-1 Discrete `32×32` — `latest` Stoch** | **`3` (`0, 1, 2`)** | `79.0 / 55.0 / 64.5%` | `66.17% ± 12.09%` | `0.4686 ± 0.0511` | `70.7%` | `93.5%` | `+17.67 pp` vs 4b (`2.53×` params; no capacity-matched Gaussian control) |
| **Exp 5B-1 Discrete `32×32` — `best` Greedy** | **`3` (`0, 1, 2`)** | `79.0 / 59.0 / 59.5%` | `65.83% ± 11.41%` | `0.4789 ± 0.0590` | `73.2%` | `89.8%` | `+14.33 pp` vs 4b |
| **Exp 5B-1 Discrete `32×32` — `best` Stoch** | **`3` (`0, 1, 2`)** | `79.0 / 56.5 / 64.5%` | `66.67% ± 11.41%` | `0.4654 ± 0.0563` | `73.3%` | `90.7%` | `+19.83 pp` vs 4b |
| Exp 4b Decoupled (Gaussian 32-d) — `latest` Greedy | `3` (`0, 1, 2`) | `41.0 / 57.5 / 43.0%` | `47.17% ± 9.00%` | `0.3508 ± 0.0606` | `62.3%` | `75.5%` | `+11.42 pp` vs Base (`+12.0` s0 / `+15.0` s1) |
| Exp 4b Decoupled (Gaussian 32-d) — `latest` Stoch | `3` (`0, 1, 2`) | `40.0 / 61.5 / 44.0%` | `48.50% ± 11.43%` | `0.3415 ± 0.0718` | `63.7%` | `75.5%` | `+11.50 pp` vs Base (`+9.5` s0 / `+18.0` s1) |
| Exp 4b Decoupled (Gaussian 32-d) — `best` Greedy | `3` (`0, 1, 2`) | `45.0 / 64.0 / 45.5%` | `51.50% ± 10.83%` | `0.3729 ± 0.0611` | `65.3%` | `78.3%` | `+4.50 pp` vs Base (`n=3` vs `n=2`) |
| Exp 4b Decoupled (Gaussian 32-d) — `best` Stoch | `3` (`0, 1, 2`) | `43.0 / 56.5 / 41.0%` | `46.83% ± 8.43%` | `0.3286 ± 0.0460` | `64.8%` | `71.9%` | `+4.33 pp` vs Base (`n=3` vs `n=2`) |
| Dreamer Baseline — `latest` Greedy | `2` (`0, 1`)* | `29.0 / 42.5%` | `35.75% ± 9.55%` | `0.2712 ± 0.0698` | `52.0%` | `68.2%` | `seed 2` pending |
| Dreamer Baseline — `latest` Stoch | `2` (`0, 1`)* | `30.5 / 43.5%` | `37.00% ± 9.19%` | `0.2688 ± 0.0646` | `56.5%` | `65.0%` | `seed 2` pending |
| Dreamer Baseline — `best` Greedy | `2` (`0, 1`)* | `36.5 / 57.5%` | `47.00% ± 14.85%` | `0.3249 ± 0.0870` | `62.8%` | `74.0%` | `seed 2` pending |
| *Exp 4b `V_task`-Gated `latest` Greedy (Diagnostic)* | *`1` (`seed=0` only)* | *`55.5%` (`111/200`)* | *`55.5%`* | *`0.3952`* | *`72.5%`* | *`76.6%`* | *`+14.5 pp` on `seed=0` only; **rejected across 3 seeds** (Section 7A)* |

*\*`baseline_seed2` is pending for a 3-seed Baseline comparison. See Sections 6, 8, and 9 for full per-seed breakdowns.*

- **Exp 5B-2 Stabilization (`n=3` seeds):** **70.0% ± 1.3% greedy** (`69.0 / 71.5 / 69.5%`) and **74.0% ± 2.3% stoch** (`74.5 / 76.0 / 71.5%`), with **10.7× tighter greedy cross-seed SD** (`±14.15% → ±1.32%`) and **3/3 `best == latest` at 100k**. All six target criteria were met (note: criteria were defined for the run plan, not committed in git prior to execution); see Section 9 for evidence limits.
- **Exp 5B-1 (Discrete `32×32` Categorical RSSM, `n=3` seeds):** Replacing the 32-d diagonal Gaussian latent with `32×32` straight-through categoricals + `1%` unimix + `0.8` KL balancing lifted unseen held-out `N=200` mean success from `47.2% ± 9.0%` to **`63.3% ± 14.1%`** (`latest` greedy: `79.0 / 51.5 / 59.5%`, `+16.2 pp`) and from `48.5% ± 11.4%` to **`66.2% ± 12.1%`** (`latest` stoch: `79.0 / 55.0 / 64.5%`, `+17.7 pp`), reaching `92.0%–93.5%` `succ | goal_visible` and `2.76×` lower pixel recon MSE at `$1.63` total (`$0.54/run`). Honest caveats: swapping `32-d` Gaussian for `1,024-d` categorical increased parameter count **`2.53×`** (`6.12M → 15.51M`, with no capacity-matched Gaussian control yet), and cross-seed SD widened (`±14.15%`) due to `seed 1` late `gvis` drift (`70.5% → 57.0%`) and explorer `gvis` spread (`61.5%–89.5%`), directly motivating **Exp 5B-2** (Section 9).
- **Prior Progression:** Decoupled Dual-Actor Plan2Explore (**Exp 4b**, `n=3` seeds: `41.0 / 57.5 / 43.0%` latest greedy) lifted held-out `latest` performance by **`+11.4 pp` greedy / `+11.5 pp` stoch** over `100k` Dreamer Baseline (`n=2` seeds: `29.0 / 42.5%`), which outperformed an untuned memoryless `100k` PPO baseline (`14%`) and Frozen Baseline (`4%`). On the same MPS hardware in offline Check A (Section 3), the latent Actor-Critic runs **20–27× faster** per episode than CEM (`432–584 ms/ep` vs. `11,850 ms/ep`), and **`~102–122 ms/ep`** on RTX 4090 CUDA.

### 1B. Standard Progression (`seed=0`, `N=100` `seeds 0..99` unless noted)

| Method | Training Env Steps | Eval Split (`N`, Seeds) | Win Rate | Mean Return | `goal_visible` | `succ \| goal_visible` | Inference Latency (`ms/ep`) |
|:---|---:|:---|---:|---:|---:|---:|---:|
| Random Policy | `0` | `N=100` (`0..99`) | `3.0%` (`3/100`) | `0.021` | — | — | — |
| Frozen Baseline WM + CEM (`world_model_latest.pt`) | `100,004` | `N=100` (`0..99`) | `4.0%` (`4/100`) | `0.034` | — | — | — |
| Exp 3 Offline WM (`@5k`) + CEM (`discount=0.85`) | `100,004` *(frozen replay)* | `N=50` (`0..49`) | `14.0%` (`7/50`) | `0.080` | `40.0%` (`20/50`) | `35.0%` (`7/20`) | `11,850` *(total, MPS)* |
| PPO Baseline (`ppo_latest.zip`) | `100,000` | `N=100` (`0..99`) | `14.0%` (`14/100`) | `0.134` | — | — | — |
| **Exp 4 Coupled Plan2Explore (`dreamer_latest.pt`, Stoch / Greedy)** | `100,052` | `N=100` (`0..99`) | **`0.0%` / `0.0%`** *(wireheaded)* | `0.000` | `60.0%` / `54.0%` | `0.0%` / `0.0%` | — |
| Online MiniDreamer Baseline `100k` Latest (`seed=0`, Stoch / Greedy) | `100,085` | `N=100` (`0..99`) | `30.0%` / `28.0%` | `0.221` / `0.217` | `55.0%` / `56.0%` | `54.5%` / `50.0%` | `113.4` / `102.3` *(CUDA)* |
| *Online MiniDreamer Baseline `95.2k` Best (`seed=0`, Greedy / Stoch)* | *`95,228`* | *`N=100` (`0..99`)* | *`35.0%` / `29.0%`* | *`0.247` / `0.205`* | *`57.0%` / `57.0%`* | *`61.4%` / `50.9%`* | *`~102` / `~113`* |
| Exp 4b Decoupled Plan2Explore `100k` Latest (`seed=0`, Stoch / Greedy) | `100,017` | `N=100` (`0..99`) | `41.0%` / `35.0%` | `0.288` / `0.271` | `55.0%` / `53.0%` | `74.5%` / `66.0%` | — |
| *Exp 4b Decoupled `90.4k` Best (`seed=0`, Greedy / Stoch)* | *`90,379`* | *`N=100` (`0..99`)* | *`43.0%` / `40.0%`* | *`0.324` / `0.301`* | *`58.0%` / `58.0%`* | *`74.1%` / `69.0%`* | — |
| **Exp 5B-1 Discrete `32×32` `100k` Latest (`seed=0`, Stoch / Greedy)** | **`100,061`** | **`N=100` (`0..99`)** | **`76.0%` / `74.0%`** | **`0.485` / `0.515`** | **`82.0%` / `84.0%`** | **`92.7%` / `88.1%`** | **`122.4` / `106.4`** *(CUDA)* |
| **Exp 5B-2 (RMSNorm + SiLU + Two-Hot) `100k` Latest = Best (`seed=0`, Stoch / Greedy)** | **`100,037`** | **`N=100` (`0..99`)** | **`70.0%` / `68.0%`** | **`0.471` / `0.479`** | **`79.0%` / `77.0%`** | **`88.6%` / `88.3%`** | — |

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

### Baseline Bottlenecks That Motivated Exp 4 & Exp 4b

1. **Single Seed (`seed=0`) Variance Unknown:** The initial `100k` baseline run was `seed=0` only (subsequently expanded to `seeds 0, 1` in Section 6; `baseline_seed2` pending).
2. **`~44%–45%` Unseen-Room Exploration Ceiling:** Baseline `goal_visible_rate` plateaued at `55%–57%` (`43–45/100` episodes never saw the goal, with `0.0%` wins when unseen). With sparse extrinsic rewards and a 15-step imagination horizon, the policy lacked an intrinsic novelty/disagreement signal to explore unseen rooms.
3. **Late-Stage Constant-LR Oscillation:** `dreamer_best.pt` (`95.2k`) scored `35.0%` greedy vs. `28.0%` greedy at `dreamer_latest.pt` (`100.1k`) on `N=100`—characteristic constant-LR actor-critic variance on a non-stationary world model.

---

## 5. Exp 4: Coupled Plan2Explore Curiosity (`100k` RTX 4090, `seed=0` — Wireheading Diagnosis)

Config: `configs/dreamer/fourrooms_dreamer_exp4_curiosity.yaml` (`5`-member latent disagreement ensemble, `hidden_dim=256`, `beta_intrinsic=0.02`, positive-only z-score normalization `beta_intrinsic * clip((disag - ema_mean) / ema_std, 0, 3.0)`, `ema_decay=0.99`, `warmup_updates=500`, single shared actor-critic optimizing `r_ext + r_intr`).

- **Hardware, Throughput & Cost:** `1× RTX 4090` (RunPod SECURE, `$0.89/hr`), total pod lifetime **`96.0 min`** (`5,760.7 s`; training wall time `80.95 min`), actual cost **`$1.42`** (`$1.4242`), **`4.86 ups`**, `100,052` env steps, `20,500` WM / `20,000` AC / `20,500` explorer updates, **`0` NaNs/Infs**.
- **Clear Negative Outcome (`N=100`, `seeds 0..99`):** Final win rate collapsed to **`0.0%` (`0/100`) stochastic and `0.0%` (`0/100`) greedy** (vs. 100k baseline `30.0%` / `28.0%`), with `mean_episode_length = 100.0`, **`success_given_goal_visible = 0.0%`** (`0/60` stoch, `0/54` greedy), and replay wins collapsing to `46 / 1,022` (`4.50%`, vs. `254 / 1,169` = `21.73%` baseline).
- **Clean Dissociation Between Exploration and Exploitation:**
  - Mid-run scheduled evals (`N=50`, `seeds 0..49`) confirmed Plan2Explore **genuinely boosted room exploration**, pushing `goal_visible_rate` to **`60%–74%`** across `30k–100k` (vs. `~55%–57%` baseline).
  - Right after warmup at `20,017` env steps (`dreamer_best.pt`, `ac_updates=250`), **before** critic value crossed `1.0` (`V = 0.254`, `r_ext = 0.00817 > r_intr = 0.00691`), the stochastic policy still solved **`8.0%`** on mid-run `N=50` and **`16.0%` (`16/100`, `30.2%` `succ|gvis`)** on local `N=100` (`3.0%` greedy). As soon as `V` crossed `1.0` (`V = 1.322` at `25,142` steps), success collapsed to `0.0%`.
- **Root Cause Proven by Telemetry (Termination-Avoidance Wireheading):**
  - Positive-only z-scoring is scale-invariant (`E[max(0, Z)] ≈ 0.4`), so with `beta_intrinsic = 0.02` and `gamma = 0.99`, intrinsic reward stayed perpetually `~0.007–0.008/step` (`47×` larger than imagined extrinsic reward `0.00017` at `100k`; `intr_nz_frac` rose `0.343 → 0.441` while `raw_disag` grew `13×` from `0.00047 → 0.00628`).
  - Discounted accumulation inflated imagined critic value to **`V = 1.88–2.20`** (250-update window peak `2.203` at `40.4k`, final window `1.879`, final update `1.9144`), strictly exceeding FourRooms' maximum extrinsic return **`R_max = 1.0`**. Because touching the green goal terminates the episode (`done = 1`), solving the task cost the coupled actor `~1.0–1.2` in forfeited future intrinsic return—so it actively avoided the goal while farming disagreement.

---

## 6. Exp 4b: Decoupled Dual-Actor Plan2Explore (`100k` RTX 4090, 3-Seed Confirmation)

Config: `configs/dreamer/fourrooms_dreamer_exp4b_decoupled.yaml` (`decoupled_actor=true`, `collection_mode="handoff"`, `explore_episode_prob=0.4`, `handoff_min_steps=20`, `handoff_max_steps=50`, `explorer_ac_update_every=2`, `beta_intrinsic=0.02`).

- **Architecture Fix:** Splits control into two strictly isolated imagined Actor-Critics sharing the same RSSM world model:
  1. **`task_actor_critic`:** Trained purely on extrinsic reward (`intrinsic_bonus_mean = 0.0` at every update), used for all `task_only` episodes (`60%`), post-handoff execution, and standalone evaluation.
  2. **`explorer_actor_critic`:** Trained purely on Plan2Explore disagreement (`updated every 2 joint steps`), used only for the first `Uniform[20, 50]` steps of `handoff` collection episodes (`40%`)—completely unprivileged (no goal detector).
- **Single-Job `seed=0` Cost:** `1× RTX 4090` SECURE (`$0.89/hr`), `101.5 min` pod lifetime (`83.7 min` training), **`$1.51`** (`$1.5052`), `4.41 ups`, `100,017` env steps (`13,359` explorer steps = `16.7%` of `80k` online steps), `0` NaNs. Seeds `1` and `2` plus `baseline_seed1` ran concurrently in a single 3× GPU-packed pod (Section 10).

### 6A. Per-Seed Final `N=100` (`seeds 0..99`) & Replay / Critic Health

| Run | Seed | Stoch Win (`N=100`) | Greedy Win (`N=100`) | Replay Wins (`total`) | Replay `task_only` / `handoff` Wins | Final `wm_loss` | `task_critic_V` (final / max) | `explorer_critic_V` (final) | Explorer `gvis` (HO `N=200` `latest`) | NaNs |
|:---|---:|---:|---:|---:|:---|---:|---:|---:|---:|---:|
| `baseline_seed0` | `0` | `30.0%` (`30`) | `28.0%` (`28`) | `254 / 1,169` (`21.7%`) | — | `1.1900` | `0.7735` / `0.8111` | — | — | `0` |
| `baseline_seed1` | `1` | `45.0%` (`45`) | `48.0%` (`48`) | `396 / 1,267` (`31.3%`) | — | `1.2155` | `0.7709` / `0.8357` | — | — | `0` |
| **`exp4b_seed0`** | `0` | `41.0%` (`41`) | `35.0%` (`35`) | **`318 / 1,187`** (`26.8%`) | `199/601` (`33.1%`) / `108/381` (`28.3%`) | `1.1785` | **`0.7934` / `0.8615`** | `2.2558` | `67.0%` (`134/200`) | `0` |
| **`exp4b_seed1`** | `1` | `57.0%` (`57`) | `55.0%` (`55`) | **`446 / 1,276`** (`35.0%`) | `265/635` (`41.7%`) / `174/437` (`39.8%`) | `1.2528` | **`0.7811` / `0.8773`** | `2.6100` | `74.0%` (`148/200`) | `0` |
| **`exp4b_seed2`** | `2` | `43.0%` (`43`) | `34.0%` (`34`) | **`330 / 1,211`** (`27.3%`) | `188/619` (`30.4%`) / `132/387` (`34.1%`) | `1.1886` | **`0.7377` / `0.8515`** | `2.4888` | `69.0%` (`138/200`) | `0` |

- **Anti-wireheading invariant verified 3/3 times:** `task_critic_V_mean` stayed strictly `< 1.0` across all 100k updates on every Exp 4b seed (`final: 0.74–0.79`, `max <= 0.8773`), while `explorer_critic_V_mean` absorbed the intrinsic scale (`2.26–2.61`).
- **Explorer transfer verified 3/3 times:** Standalone `explorer_actor_critic` (stochastic) reached **`70.0% ± 3.6%` `goal_visible_rate`** on held-out `N=200` `latest` (`67.5% ± 9.2%` on `best`) while taking near-zero task wins (`1.2% ± 0.8%`), feeding `108`, `174`, and `132` handoff wins into replay across seeds `0, 1, 2`.

### 6B. Multi-Seed Unseen Held-Out `N=200` (`seeds 100..299`, Standalone `task_actor_critic`)

*(Read-only CPU harness: `weights_only=True`, `torch.manual_seed(0)` per method, `sample=False` posterior, `max_steps=100`, Full-7 actions. Aggregate uncertainty reports `mean ± sample std (ddof=1)`.)*

| Checkpoint / Mode | Exp 4b (`3 seeds: 0, 1, 2`) | Baseline (`2 seeds: 0, 1`)* | Aggregate Delta (`Exp 4b − Base`) | Matched-Seed Deltas (`seed 0` / `seed 1`) | Exp 4b Mean Return | Baseline Mean Return | Exp 4b `gvis` / `succ\|gvis` | Baseline `gvis` / `succ\|gvis` |
|:---|---:|---:|---:|:---|---:|---:|:---|:---|
| **`latest` / `greedy`** | **`47.17% ± 9.00%`** (`41.0 / 57.5 / 43.0`) | `35.75% ± 9.55%` (`29.0 / 42.5`) | **`+11.42 pp`** | **`+12.0 pp`** / **`+15.0 pp`** | `0.3508 ± 0.0606` | `0.2712 ± 0.0698` | `62.3%` / `75.5%` | `52.0%` / `68.2%` |
| **`latest` / `stoch`** | **`48.50% ± 11.43%`** (`40.0 / 61.5 / 44.0`) | `37.00% ± 9.19%` (`30.5 / 43.5`) | **`+11.50 pp`** | **`+9.5 pp`** / **`+18.0 pp`** | `0.3415 ± 0.0718` | `0.2688 ± 0.0646` | `63.7%` / `75.5%` | `56.5%` / `65.0%` |
| **`best` / `greedy`** | **`51.50% ± 10.83%`** (`45.0 / 64.0 / 45.5`) | `47.00% ± 14.85%` (`36.5 / 57.5`) | **`+4.50 pp`** | **`+8.5 pp`** / **`+6.5 pp`** | `0.3729 ± 0.0611` | `0.3249 ± 0.0870` | `65.3%` / `78.3%` | `62.8%` / `74.0%` |
| **`best` / `stoch`** | **`46.83% ± 8.43%`** (`43.0 / 56.5 / 41.0`) | `42.50% ± 7.78%` (`37.0 / 48.0`) | **`+4.33 pp`** | **`+6.0 pp`** / **`+8.5 pp`** | `0.3286 ± 0.0460` | `0.2860 ± 0.0600` | `64.8%` / `71.9%` | `57.3%` / `73.9%` |

- **What holds cleanly:** Exp 4b outperforms Baseline on **2/2 matched seeds across all 4 metrics** (`+6.0` to `+18.0 pp`), delivers a large **`+11.4` to `+11.5 pp`** mean gain on the unbiased `dreamer_latest.pt` checkpoint with noticeably smaller `best → latest` greedy decay (`-2.5` to `-6.5 pp` vs. Baseline's `-7.5` to `-15.0 pp`), and reaches **`64.0%` (`128/200`)** on `exp4b_seed1` (`best` greedy, `85.3%` `succ|gvis`).
- **Honest variance & unbalanced-sample caveat:** Cross-seed variance at 100k steps is large (`8.4–14.9 pp` sample std). Training `seed=1` was substantially stronger for **both** algorithms (`baseline_seed1` hit `57.5%` on `best/greedy`, exceeding `exp4b_seed0` `45.0%` and `exp4b_seed2` `45.5%`, while `exp4b_seed1` reached `64.0%`). Because `baseline_seed2` has not yet been run, the `best` aggregate margin (`+4.50 pp`) compares `n=3` vs. `n=2`, giving `seed=1` `50%` weight in Baseline vs. `33%` in Exp 4b. Running `baseline_seed2` is the clean next step for an exact 3-vs-3 paired table.

![Exp 4 Wireheading Diagnosis and Exp 4b Multi-Seed Confirmation](plots/dreamer_exp4_vs_exp4b_diagnosis.png)

---

## 7. Unprivileged `V_task`-Gated Test-Time Switching (`$0.00` Local Diagnostic, `seed=0`)

Because Exp 4b checkpoints contain both a high-coverage explorer (`70.0% ± 3.6%` `gvis`) and a high-precision task actor (`75.5%–78.3%` `succ|gvis`), we ran a zero-cost (`$0.00`, read-only local CPU) diagnostic on `exp4b_seed0` testing whether the raw learned scalar `V_task(z) = task_actor_critic.critic(state.features())` can gate test-time switching from explorer to task actor **without any privileged goal signal**.

- **Strict Dev/Held-Out Protocol:** Candidate thresholds (`9`-point grid `[0.6 .. 1.1]`, stepwise and irreversible latched) and timed handoff controls (`K ∈ {15, 25, 35}`) were swept and locked strictly on development `seeds 0..99` (`N=100`), then evaluated once without retuning on unseen held-out `seeds 100..299` (`N=200`).
- **Learned Value Separation (Dev `seeds 0..99`):** `V_task(z)` strongly separates goal-visible from non-visible decision states with **`AUROC = 0.917–0.937`** across all 6 checkpoint/behavior traces (`0.9362` `latest` greedy task, `0.9328` `latest` stoch task, `0.9174` `latest` stoch explorer; `0.9335–0.9365` on `best`).

### Held-Out `N=200` (`seeds 100..299`, `exp4b_seed0` Single Training Seed)

| Checkpoint & Task Mode | Standalone `task` | Timed Control (`K`) | Locked `V_task`-Gate | `V_task` vs. `task` (`McNemar p`) | `V_task` `gvis` / `succ\|gvis` / No-Op |
|:---|---:|---:|---:|---:|:---|
| **`latest` / Greedy** | `41.0%` (`82/200`) | `49.0%` (`K=25`) | **`55.5%` (`111/200`, stepwise `0.7875`)** | **`+14.5 pp` (`p=0.0001`)** | **`72.5%` / `76.6%` / `1.5%`** *(ret `0.3952`)* |
| **`latest` / Stoch** | `40.0%` (`80/200`) | `47.5%` (`K=35`) | **`50.5%` (`101/200`, latched `0.9125`)** | **`+10.5 pp` (`p=0.0065`)** | **`71.0%` / `71.1%` / `1.4%`** *(ret `0.3440`)* |
| **`best` / Greedy** | `45.0%` (`90/200`) | **`51.0%` (`K=35`)** | `43.5%` (`87/200`, stepwise `0.85`) | `-1.5 pp` (`p=0.7552`); `-7.5 pp` vs timed (`p=0.0315`) | `65.5%` / `66.4%` / `1.0%` *(ret `0.3218`)* |
| **`best` / Stoch** | `43.0%` (`86/200`) | `47.0%` (`K=35`) | `44.0%` (`88/200`, latched `0.9125`) | `+1.0 pp` (`p=0.8804`); `-3.0 pp` vs timed (`p=0.4050`) | `65.5%` / `67.2%` / `1.2%` *(ret `0.2908`)* |

- **Honest Verdict (Strong Mechanism + Calibration Fragility):** On `dreamer_latest.pt`, unprivileged `V_task` gating produced a statistically strong **`+14.5 pp` held-out jump to `55.5%` (`111/200`, `p=0.0001`)**, lifting `goal_visible_rate` to `72.5%` while cutting greedy no-ops from `11.4% → 1.5%` (`85.2%` explorer steps, `1.615` switches/ep). However, on `dreamer_best.pt` (same `seed=0` run), the dev-locked fixed scalar threshold (`0.85`) over-delegated to the explorer (`93.8%` explorer steps, `22.3%` explorer-trace false negatives) and underperformed both standalone (`45.0%`) and timed handoff (`51.0%`). Because raw critic value scale drifts across checkpoints and seeds, **self-normalized / online-quantile gating** was subsequently evaluated zero-shot across all 3 seeds in Section 7A below. *(RNG note: local standalone `latest` stoch re-eval under fixed `torch.manual_seed(0)` scores `38.0%` on dev `0..99` vs. `41.0%` on the ongoing training RNG stream; all held-out comparisons above use the exact same local RNG convention.)*

### 7A. 3-Seed Zero-Shot Self-Normalized Gating Follow-Up (Negative Result)

To test whether removing raw critic-scale drift yields a general Exp 4b test-time wrapper, we ran a strictly read-only (`$0.00` local CPU), unprivileged 3-seed zero-shot diagnostic across all 6 Exp 4b checkpoints (`seeds 0, 1, 2 × {latest, best}`):

- **Zero-Leakage Protocol:** For each method, a single global hyperparameter was swept and locked strictly on `exp4b_seed0` (`latest` + `best`) dev `seeds 0..99` (greedy) **before** running any evaluation on `exp4b_seed1`, `exp4b_seed2`, or unseen held-out `seeds 100..299` (`N = 200` per checkpoint = **`600` pooled episodes per checkpoint type**, exact matched episodes for two-sided McNemar tests). Three self-normalized gates were tested against standalone `task` and Timed Handoff (`K* = 40`):
  - **Gate A (`ema_norm`, `alpha* = 0.70`):** normalizes `V_task` via each checkpoint's stored `return_ema_low/high`.
  - **Gate B (`unlabeled_quantile`, `q* = 0.50`):** sets per-checkpoint `tau_auto` to the `q`-quantile of `V_task` on 20 unlabeled explorer rollouts (`seeds 900..919`, zero rewards/labels read).
  - **Gate C (`imagined_reward`, `rho* = 0.50`):** gates on `max_{h=1..8} reward_head(feat_{t+h})` in imagination.

#### Pooled 3-Seed Held-Out Results (`N = 600` per Checkpoint Type, Greedy; `mean ± sample std (ddof=1)`)

| Method (Global Param Locked on `seed=0` Dev) | `latest` Win Rate (`N=600`) | `latest` Δ vs `task` (`McNemar p`) | `latest` Return | `best` Win Rate (`N=600`) | `best` Δ vs `task` (`McNemar p`) | `best` Return |
|:---|---:|---:|---:|---:|---:|---:|
| **Standalone `task`** | `47.2% ± 9.0%` (`283/600`) | — | `0.351` | **`51.5% ± 10.8%`** (`309/600`) | — | **`0.373`** |
| **Timed Handoff (`K*=40`)** | **`52.7% ± 7.9%`** (`316/600`) | **`+5.5 pp` (`p=0.0061`)** | `0.277` | `50.5% ± 10.0%` (`303/600`) | `-1.0 pp` (`p=0.624`) | `0.257` |
| **Gate B: `unlabeled_quantile` (`q*=0.50`)** | `50.8% ± 4.2%` (`305/600`) | `+3.7 pp` (`p=0.101`) | **`0.361`** | `45.2% ± 8.4%` (`271/600`) | **`-6.3 pp` (`p=0.0018`)** | `0.321` |
| **Gate C: `imagined_reward` (`rho*=0.50`)** | `47.3% ± 2.1%` (`284/600`) | `+0.2 pp` (`p=1.00`) | `0.340` | `41.2% ± 7.2%` (`247/600`) | **`-10.3 pp` (`p=3.6e-7`)** | `0.299` |
| **Gate A: `ema_norm` (`alpha*=0.70`)** | `47.8% ± 7.3%` (`287/600`) | `+0.7 pp` (`p=0.816`) | `0.330` | `38.3% ± 4.0%` (`230/600`) | **`-13.2 pp` (`p=4.6e-10`)** | `0.275` |

*(Stochastic mode check on the strongest self-normalized gate, Gate B `q*=0.50`, showed the same pattern: `50.2% ± 2.8%` vs. `48.5% ± 11.4%` standalone on `latest` [`+1.7 pp`, `p=0.463`, return `0.356` vs. `0.342`], and `42.3% ± 3.8%` vs. `46.8% ± 8.4%` on `best` [`-4.5 pp`, `p=0.0328`, return `0.303` vs. `0.329`].)*

- **Why `seed=0` Fooled Single-Seed Tuning:** On `exp4b_seed0` (`latest`), the standalone task actor under-explored (`53.0%` `gvis`, `11.4%` no-op), so delegating `91%` of steps to the explorer yielded a `+21.0 pp` `gvis` surge (`53.0% → 74.0%`, Gate B `55.5%`, `+14.5 pp`, `p=8.2e-5`) and also lifted `seed0 best` (`45.0% → 47.0%`). By contrast, strong seed `exp4b_seed1` already reached **`71.0%` (`latest`) / `75.0%` (`best`) `gvis` standalone** (and `exp4b_seed2 best` had a weaker `61.0%` `gvis` explorer), leaving little or negative exploration headroom.
- **Stepwise Flip-Back Tax:** Under explorer-first stepwise gating (`85%–98%` explorer steps), momentary `V_task` dips during navigation triggered **`1.2–2.0` switches/ep**, handing control back to the goal-avoiding explorer mid-approach. This cut `succ|gvis` by `-12` to `-31 pp` on strong checkpoints and hurt `exp4b_seed1` by **`-10.0 pp` (`latest`, `p=0.0078`) to `-11.5 pp` (`best`, `p=0.0022`)** under Gate B (and up to `-26.0 pp` under Gate A on `best`). Timed Handoff (`K*=40`) avoided flip-backs (`1.00` switch/ep) and lifted `latest` on `3/3` seeds (`+5.5 pp`, `p=0.0061`), but wasted 40 steps up front and lost `-0.074` (`latest`) / `-0.116` (`best`) mean return.
- **Conclusion (Rejected):** **Explorer-first stepwise test-time gating is rejected as a general Exp 4b wrapper.** While Gate B acts as a variance-compressing rescue heuristic for under-exploring checkpoints, every tested self-normalized gate significantly regresses pooled `best` performance (`-6.3` to `-13.2 pp`, all `p <= 0.0018`). **Only the standalone Exp 4b decoupled training gain holds across seeds.** Any future test-time switching work would require a task-first stall fallback and/or latched hysteresis commitment rather than explorer-first stepwise switching.

---

## 8. Exp 5B-1: Discrete `32×32` Categorical RSSM (`100k` RTX 4090, 3-Seed Evaluation)

Config: `configs/dreamer/fourrooms_dreamer_exp5_discrete_rssm.yaml` (extends `fourrooms_dreamer_exp4b_decoupled.yaml` by swapping the latent parameterization; note capacity confound below).

- **Architectural Delta vs. Exp 4b (and Capacity Confound):**
  - Replaced the 32-d diagonal Gaussian latent with a **Discrete `32×32` Categorical RSSM** (`stoch_type: categorical`, `32` categoricals × `32` classes = `1,024`-dim flattened one-hot state).
  - Straight-through one-hot sampling during training (`z = one_hot + probs - probs.detach()`) and deterministic hard-argmax one-hot at evaluation (`sample=False`), with `unimix_ratio: 0.01` (`1%` uniform mixture floor).
  - Canonical single-pass KL balancing (`kl_balance: 0.8` = `0.8 · KL(sg(post) || prior) + 0.2 · KL(post || sg(prior))`, `free_nats: 1.0`, `beta_kl: 1.0`).
  - All other hyperparameters (decoupled dual-actor Plan2Explore, `40%` `[20, 50]` handoff, chroma-weighted decoder, `horizon=15`, `discount=0.99`, `lambda=0.95`, `100k` env steps, seeds `0, 1, 2`) remained identical to Exp 4b.
  - **Capacity confound:** Expanding the stochastic latent from `32` dims to `1,024` dims increased total parameters **`2.53×`** (`6.12M → 15.51M`). No capacity-matched Gaussian control has been run yet, so Exp 5B-1's gain combines discrete latent structure and higher parameter capacity.
- **Scale, Throughput & Cost Efficiency:**
  - Total parameters/seed grew **`2.53×`** from Exp 4b's **`6.12M`** (`4.53M` WM + `0.42M` Task AC + `0.42M` Explorer AC + `0.75M` Ensemble) to **`15.51M`** (`9.85M` WM + `1.18M` Task AC + `1.18M` Explorer AC + `3.29M` Ensemble) due to the `1,024`-dim discrete stochastic state.
  - All 3 seeds (`0, 1, 2`) ran concurrently on **one** RTX 4090 SECURE pod (`$0.89/hr`, `109.9 min` pod lifetime = `98.8 min` upload+training + `10.4 min` sync; `active_pods == 0` verified post-run) at **`3.993 ups`** (**`92.4%`** of Exp 4b's `4.32 ups` concurrent pack) for **`$1.63` total (`$0.54 / 100k run`)**.

### 8A. Exact 3-vs-3 Held-Out `N=200` (`N=600` Pooled, `seeds 100..299`, Standalone `task_actor_critic`)

*(Evaluated identically via read-only CPU harness with `weights_only=True`, `torch.manual_seed(0)` per method, deterministic posterior `sample=False`, `max_steps=100`, Full-7 actions. Aggregate values report `mean ± sample SD (ddof=1)` across `n=3` training seeds; population SD `ddof=0` in parentheses. Within-checkpoint McNemar `p`-values test paired episode outcomes across fixed checkpoints [`N=600`], not across-seed statistical significance over `n=3` training seeds.)*

| Checkpoint / Mode | **Exp 5B-1** (`3 seeds: 0, 1, 2`) | **Exp 4b** (`3 seeds: 0, 1, 2`) | **Delta (`5B-1 − 4b`)** | Matched-Seed Deltas (`s0 / s1 / s2`) | Within-Ckpt Episode McNemar (`N=600`, `n10 / n01`, `p`) | Mean Return (`5B-1` vs `4b`) | `gvis` / `succ\|gvis` (`5B-1` vs `4b`) |
|:---|---:|---:|---:|:---|:---|---:|:---|
| **`latest` / `greedy`** | **`63.33% ± 14.15%`** (`±11.55%`)<br>*(79.0 / 51.5 / 59.5)* | `47.17% ± 9.00%` (`±7.35%`)<br>*(41.0 / 57.5 / 43.0)* | **`+16.17 pp`** | `+38.0` / `-6.0` / `+16.5` | `152 / 55`, `p = 1.05e-11` | **`0.4732`** vs `0.3508` (`+0.122`) | **`68.7%` / `92.0%`** vs `62.3%` / `75.5%` |
| **`latest` / `stoch`** | **`66.17% ± 12.09%`** (`±9.87%`)<br>*(79.0 / 55.0 / 64.5)* | `48.50% ± 11.43%` (`±9.34%`)<br>*(40.0 / 61.5 / 44.0)* | **`+17.67 pp`** | `+39.0` / `-6.5` / `+20.5` | `155 / 49`, `p = 5.13e-14` | **`0.4686`** vs `0.3415` (`+0.127`) | **`70.7%` / `93.5%`** vs `63.7%` / `75.5%` |
| **`best` / `greedy`** | **`65.83% ± 11.41%`** (`±9.31%`)<br>*(79.0 / 59.0 / 59.5)* | `51.50% ± 10.83%` (`±8.84%`)<br>*(45.0 / 64.0 / 45.5)* | **`+14.33 pp`** | `+34.0` / `-5.0` / `+14.0` | `136 / 50`, `p = 2.19e-10` | **`0.4789`** vs `0.3729` (`+0.106`) | **`73.2%` / `89.8%`** vs `65.3%` / `78.3%` |
| **`best` / `stoch`** | **`66.67% ± 11.41%`** (`±9.31%`)<br>*(79.0 / 56.5 / 64.5)* | `46.83% ± 8.43%` (`±6.88%`)<br>*(43.0 / 56.5 / 41.0)* | **`+19.83 pp`** | `+36.0` / `+0.0` / `+23.5` | `155 / 36`, `p = 8.57e-19` | **`0.4654`** vs `0.3286` (`+0.137`) | **`73.3%` / `90.7%`** vs `64.8%` / `71.9%` |

- **Target Criteria Outcome (PASS, with variance & capacity caveats):** Exp 5B-1 exceeded both run-plan target bars (`latest greedy > 52.2%` / `>= +5 pp` and `best greedy > 55%`; note these target bars were not committed in git prior to the run) on the 3-seed mean, improving strongly on seeds `0` and `2` while `seed 1` slightly trailed `exp4b_seed1` (`51.5%` vs `57.5%` latest greedy). Within-checkpoint episode-level `gvis` deltas over the 600 paired episodes were `+6.33 pp` (`latest/greedy`), `+7.00 pp` (`latest/stoch`), `+7.83 pp` (`best/greedy`), and `+8.50 pp` (`best/stoch`).

### 8B. Per-Seed Final `N=100` (`seeds 0..99`), Replay & Discrete RSSM Health Diagnostics

| Run | Seed | Final `N=100` Stoch / Greedy | Replay Wins (`total`) | Replay `task_only` / `handoff` | `recon_loss` (last-2k) | `wm_kl_raw` (last-2k) | `wm_post_entropy` (last-2k / final) | `task_critic_V` (final / max) | Explorer `gvis` (HO `N=200` `latest`) | NaNs |
|:---|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|
| **`exp5b1_seed0`** | `0` | **`76.0%` / `74.0%`** | **`451 / 1,277`** (`35.3%`) | `39.1%` / `44.0%` | **`0.000637`** | `1.161` | `42.24` / `43.07` | **`0.6986` / `0.9272`** | **`89.5%`** (`179/200`) | `0` |
| **`exp5b1_seed1`** | `1` | `53.0%` / `57.0%` | `425 / 1,274` (`33.4%`) | `40.8%` / `36.6%` | **`0.000792`** | `1.254` | `40.83` / `41.59` | **`0.7729` / `0.8047`** | `61.5%` (`123/200`) | `0` |
| **`exp5b1_seed2`** | `2` | `58.0%` / `49.0%` | `402 / 1,259` (`31.9%`) | `35.1%` / `40.4%` | **`0.000703`** | `1.301` | `43.11` / `41.51` | **`0.6231` / `0.7088`** | `64.5%` (`129/200`) | `0` |
| **Exp 5B-1 Mean** | `0..2` | **`62.3%` / `60.0%`** | **`33.5%`** | `38.3%` / `40.3%` | **`0.000711`** | **`1.239`** | **`42.06` / `42.06`** | **`< 1.0` (3/3)** | **`71.8% ± 15.4%`** | **`0`** |
| Exp 4b Mean *(ref)* | `0..2` | `47.0%` / `41.3%` | `29.7%` | `35.1%` / `34.1%` | `0.001961` | — *(`kl_loss 1.065`)* | — *(Gaussian)* | `< 1.0` (3/3) | `70.0% ± 3.6%` | `0` |

- **Diagnostic Observations — Why Discrete Latents Improved Visual Grounding:**
  1. **`2.76×` Sharper Visual World Model (`-63.8%` recon MSE):** Last-2k pixel reconstruction MSE dropped from `0.001961` (Exp 4b) to **`0.000711`**, while `wm_post_entropy` settled squarely in the healthy interior (**`40.8–43.1 nats`**, `~1.31 nats/categorical` vs. theoretical unimix bounds `[2.81, 110.90]` nats) and `wm_kl_raw` carried genuine dynamics information above the `1.0`-nat free-bits floor (**`1.16–1.30 nats`**, `wm_kl_dyn == wm_kl_rep = 1.46–1.62` final). Discrete categoricals avoid Gaussian mode-averaging blur on sharp gridworld walls, doorways, headings, and the green goal cell.
  2. **Near-Ceiling Goal Conversion (`92.0%–93.5%` `succ|gvis`):** Every Exp 5B-1 seed exceeded **`90%` `succ|gvis`** on both `latest greedy` (`94.0% / 90.4% / 91.5%`, mean **`92.0%`** vs Exp 4b `75.5%`, **`+16.5 pp`**) and `latest stoch` (`94.0% / 90.2% / 96.3%`, mean **`93.5%`**, **`+18.0 pp`**).
  3. **Zero Wireheading, Zero NaNs & Reduced Late Collapse:** `task_critic_V_mean` stayed strictly `< 1.0` across all **`60,250` logged updates** (`0` NaNs/Infs across `20,250 + 20,000 + 20,000` updates), and both `seed 0` (`79.0%` held-out) and `seed 2` (`59.5%` greedy / `64.5%` stoch) achieved their peak performance at the final `100k` checkpoint (`dreamer_best.pt == dreamer_latest.pt`).
- **Honest Caveat — Remaining Bottleneck & Exp 5B-2 Motivation:**
  - **`~85%` of remaining misses are `goal_never_visible` episodes:** With `succ|gvis` already at `92.0%–93.5%`, exploration coverage (`gvis` averaging `68.7%` latest greedy / `73.2%` best greedy) is now the dominant ceiling.
  - **Wider cross-seed variance (`±14.1%` sample std on `latest greedy`):** While `seed 0` surged to **`79.0%`** (`158/200`, backed by explorer `89.5%` `gvis`), `seed 1` peaked at `75.6k` (`59.0%` greedy, `70.5%` `gvis`) and drifted down in `gvis` to `57.0%` by `100k` (`51.5%` greedy, `-6.0 pp` vs `exp4b_seed1` `57.5%`, `p=0.182` n.s.) even as its conversion *rose* from `83.7% → 90.4%`. Standalone explorer `gvis` also spread widely (**`61.5%–89.5%`**, `±15.4%` std vs Exp 4b `±3.6%`), consistent with unnormalized `1,024`-dim categorical inputs driving noisier disagreement ensemble scales across seeds.
  - **Follow-up (Exp 5B-2, Section 9):** Tested RMSNorm + SiLU + the symlog two-hot critic with inherited KL settings; the earlier asymmetric-KL proposal was not part of this run.

![Exp 5B-1 Discrete 32×32 Categorical RSSM Evaluation](plots/dreamer_exp5b1_discrete_rssm.png)

---

## 9. Exp 5B-2: Stabilization (RMSNorm + SiLU + Symlog Two-Hot 255-Bin Critic)

Config: [configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml](configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml) (extends `fourrooms_dreamer_exp5_discrete_rssm.yaml`).

- **Architecture:** RMSNorm + SiLU in world-model, actor-critic and disagreement MLPs; task and explorer critics use 255 two-hot symlog bins over `[-20, 20]`. Discrete `32×32` RSSM, decoupled Plan2Explore, handoff and KL settings inherit Exp 5B-1. This bundled intervention does not isolate individual causal contributions.
- **Execution:** **14.79M** parameters (14,788,303), **3.131 ups** averaged over three concurrent 100k runs on **1× RTX 4090 SECURE**. Pod lifetime **137.9 min**, total **$2.05 / $0.68 per run**. All jobs exited zero; the run report verified **active_pods == 0** post-run.
- **Numerics:** **0 NaNs/Infs** in available logs: 20,000 updates each for s0/s1 and all 77 heartbeats plus final summary for s2. All recovered checkpoints loaded with `weights_only=True`.

### 9A. Exact Held-Out Per-Seed and Aggregate Results

Standalone task actor, unseen episode seeds `100..299`, **N=200 per training seed / N=600 pooled**. CPU evaluation used `torch.manual_seed(0)` per method, deterministic posterior `sample=False`, Full-7 actions and `max_steps=100`. Values are mean ± sample SD (`ddof=1`; population SD in parentheses) over `n=3` training seeds. Exact two-sided McNemar `p`-values in the tables below are **within-checkpoint episode-level paired tests across fixed checkpoints (`N=600`)**, not across-seed significance tests over training seeds. Baseline has two training seeds (`N=400`), so its column is descriptive.

| Run | Checkpoint (`env_steps`) | Mode | Success (`N=200`) | Mean Return | `goal_visible_rate` | `succ\|gvis` | Matched Delta vs Exp 5B-1 |
|---|---|---|---:|---:|---:|---:|---:|
| **`exp5b2_seed0`** | `latest` (`100,037`) | `greedy` | **`69.0%`** (`138/200`) | `0.4848` | `71.5%` (`143/200`) | **`96.5%`** | `-10.0 pp` (`p=0.0205`) |
| **`exp5b2_seed1`** | `latest` (`100,027`) | `greedy` | **`71.5%`** (`143/200`) | `0.5099` | `75.0%` (`150/200`) | **`95.3%`** | **`+20.0 pp`** (`p=2.8e-7`) |
| **`exp5b2_seed2`** | `latest`* (`100,077`) | `greedy` | **`69.5%`** (`139/200`) | `0.4885` | `73.5%` (`147/200`) | **`94.6%`** | **`+10.0 pp`** (`p=0.0225`) |
| `exp5b1_seed0` | `latest` (`100,061`) | `greedy` | `79.0%` (`158/200`) | `0.5435` | `84.0%` (`168/200`) | `94.0%` | `—` |
| `exp5b1_seed1` | `latest` (`100,065`) | `greedy` | `51.5%` (`103/200`) | `0.4110` | `57.0%` (`114/200`) | `90.4%` | `—` |
| `exp5b1_seed2` | `latest` (`100,004`) | `greedy` | `59.5%` (`119/200`) | `0.4652` | `65.0%` (`130/200`) | `91.5%` | `—` |
| **`exp5b2_seed0`** | `latest` (`100,037`) | `stoch` | **`74.5%`** (`149/200`) | `0.4991` | `79.0%` (`158/200`) | **`94.3%`** | `-4.5 pp` (`p=0.314`) |
| **`exp5b2_seed1`** | `latest` (`100,027`) | `stoch` | **`76.0%`** (`152/200`) | `0.5185` | `79.5%` (`159/200`) | **`95.6%`** | **`+21.0 pp`** (`p=1.0e-7`) |
| **`exp5b2_seed2`** | `latest`* (`100,077`) | `stoch` | **`71.5%`** (`143/200`) | `0.4893` | `75.0%` (`150/200`) | **`95.3%`** | **`+7.0 pp`** (`p=0.0869`) |
| `exp5b1_seed0` | `latest` (`100,061`) | `stoch` | `79.0%` (`158/200`) | `0.5171` | `84.0%` (`168/200`) | `94.0%` | `—` |
| `exp5b1_seed1` | `latest` (`100,065`) | `stoch` | `55.0%` (`110/200`) | `0.4153` | `61.0%` (`122/200`) | `90.2%` | `—` |
| `exp5b1_seed2` | `latest` (`100,004`) | `stoch` | `64.5%` (`129/200`) | `0.4736` | `67.0%` (`134/200`) | `96.3%` | `—` |
| **`exp5b2_seed0`** | `best` (`100,037`) | `greedy` | **`69.0%`** (`138/200`) | `0.4848` | `71.5%` (`143/200`) | **`96.5%`** | `-10.0 pp` (`p=0.0205`) |
| **`exp5b2_seed1`** | `best` (`100,027`) | `greedy` | **`71.5%`** (`143/200`) | `0.5099` | `75.0%` (`150/200`) | **`95.3%`** | **`+12.5 pp`** (`p=0.0035`) |
| **`exp5b2_seed2`** | `best` (`100,077`) | `greedy` | **`69.5%`** (`139/200`) | `0.4885` | `73.5%` (`147/200`) | **`94.6%`** | **`+10.0 pp`** (`p=0.0225`) |
| `exp5b1_seed0` | `best` (`100,061`) | `greedy` | `79.0%` (`158/200`) | `0.5435` | `84.0%` (`168/200`) | `94.0%` | `—` |
| `exp5b1_seed1` | `best` (`75,590`) | `greedy` | `59.0%` (`118/200`) | `0.4280` | `70.5%` (`141/200`) | `83.7%` | `—` |
| `exp5b1_seed2` | `best` (`100,004`) | `greedy` | `59.5%` (`119/200`) | `0.4652` | `65.0%` (`130/200`) | `91.5%` | `—` |
| **`exp5b2_seed0`** | `best` (`100,037`) | `stoch` | **`74.5%`** (`149/200`) | `0.4991` | `79.0%` (`158/200`) | **`94.3%`** | `-4.5 pp` (`p=0.314`) |
| **`exp5b2_seed1`** | `best` (`100,027`) | `stoch` | **`76.0%`** (`152/200`) | `0.5185` | `79.5%` (`159/200`) | **`95.6%`** | **`+19.5 pp`** (`p=1.8e-6`) |
| **`exp5b2_seed2`** | `best` (`100,077`) | `stoch` | **`71.5%`** (`143/200`) | `0.4893` | `75.0%` (`150/200`) | **`95.3%`** | **`+7.0 pp`** (`p=0.0869`) |
| `exp5b1_seed0` | `best` (`100,061`) | `stoch` | `79.0%` (`158/200`) | `0.5171` | `84.0%` (`168/200`) | `94.0%` | `—` |
| `exp5b1_seed1` | `best` (`75,590`) | `stoch` | `56.5%` (`113/200`) | `0.4054` | `69.0%` (`138/200`) | `81.9%` | `—` |
| `exp5b1_seed2` | `best` (`100,004`) | `stoch` | `64.5%` (`129/200`) | `0.4736` | `67.0%` (`134/200`) | `96.3%` | `—` |

*\*All 3 Exp 5B-2 seeds achieved `best == latest` at the exact final 100k step (`wm_upd=20000, ac_upd=19500, is_final=True`); for `exp5b2_seed2`, `latest` evaluates the recovered `is_final=True` `dreamer_best.pt` checkpoint (best/latest weight equality was directly verified on s0/s1; s2 equivalence is inferred from final metadata and zero intervening updates, see Section 9E).*

| Checkpoint / Mode | **Exp 5B-2** (`3 seeds: 0,1,2`) | **Exp 5B-1** (`3 seeds: 0,1,2`) | Exp 4b (`3 seeds: 0,1,2`) | Baseline (`2 seeds: 0,1`) | **Delta (`5B-2 − 5B-1`)** | Matched-Seed Deltas (`s0 / s1 / s2`) | Within-Ckpt Episode McNemar (`N=600`, `n10 / n01`, `p`) | Mean Return (`5B-2` vs `5B-1`) | `gvis` / `succ\|gvis` (`5B-2` vs `5B-1`) |
|---|---|---|---|---|---:|---|---|---|---|
| **`latest` / `greedy`** | **`70.00% ± 1.32%`** (`±1.08%`) | `63.33% ± 14.15%` (`±11.55%`) | `47.17% ± 9.00%` | `35.75% ± 9.55%` | **`+6.67 pp`** | `-10.0 / +20.0 / +10.0` | `120 / 80`, **`p = 0.00569`** | `0.4944` vs `0.4732` (`+0.021`) | **`73.3%` / `95.5%`** vs `68.7%` / `92.0%` |
| **`latest` / `stoch`** | **`74.00% ± 2.29%`** (`±1.87%`) | `66.17% ± 12.09%` (`±9.87%`) | `48.50% ± 11.43%` | `37.00% ± 9.19%` | **`+7.83 pp`** | `-4.5 / +21.0 / +7.0` | `116 / 69`, **`p = 0.000678`** | `0.5023` vs `0.4686` (`+0.034`) | **`77.8%` / `95.1%`** vs `70.7%` / `93.5%` |
| **`best` / `greedy`** | **`70.00% ± 1.32%`** (`±1.08%`) | `65.83% ± 11.41%` (`±9.31%`) | `51.50% ± 10.83%` | `47.00% ± 14.85%` | **`+4.17 pp`** | `-10.0 / +12.5 / +10.0` | `116 / 91`, `p = 0.0951` | `0.4944` vs `0.4789` (`+0.016`) | **`73.3%` / `95.5%`** vs `73.2%` / `89.8%` |
| **`best` / `stoch`** | **`74.00% ± 2.29%`** (`±1.87%`) | `66.67% ± 11.41%` (`±9.31%`) | `46.83% ± 8.43%` | `42.50% ± 7.78%` | **`+7.33 pp`** | `-4.5 / +19.5 / +7.0` | `116 / 72`, **`p = 0.00164`** | `0.5023` vs `0.4654` (`+0.037`) | **`77.8%` / `95.1%`** vs `73.3%` / `90.7%` |

- **Pooled `gvis` McNemar (`N=600`, Exp 5B-2 vs Exp 5B-1):** Statistically significant gains on `latest/greedy` (**`+4.67 pp`**, `105/77`, `p = 0.0451`), `latest/stoch` (**`+7.17 pp`**, `106/63`, `p = 0.00117`), and `best/stoch` (**`+4.50 pp`**, `91/64`, `p = 0.0364`), and tied on `best/greedy` (`+0.17 pp`, `89/88`, `p = 1.0`) while **`succ|gvis` jumped `+5.7 pp` (`89.8% → 95.5%`)**.

Per-seed success (%) across all reference methods; tuples list training seeds s0 / s1 / s2 (Baseline has only s0 / s1).

| Checkpoint / mode | Exp 5B-2 | Exp 5B-1 | Exp 4b | Baseline |
|---|---:|---:|---:|---:|
| latest / greedy | 69.0 / 71.5 / 69.5 | 79.0 / 51.5 / 59.5 | 41.0 / 57.5 / 43.0 | 29.0 / 42.5 |
| latest / stoch | 74.5 / 76.0 / 71.5 | 79.0 / 55.0 / 64.5 | 40.0 / 61.5 / 44.0 | 30.5 / 43.5 |
| best / greedy | 69.0 / 71.5 / 69.5 | 79.0 / 59.0 / 59.5 | 45.0 / 64.0 / 45.5 | 36.5 / 57.5 |
| best / stoch | 74.5 / 76.0 / 71.5 | 79.0 / 56.5 / 64.5 | 43.0 / 56.5 / 41.0 | 37.0 / 48.0 |

### 9B. Standalone Explorer

| Run | `latest` `goal_visible_rate` | `latest` Success | `best` `goal_visible_rate` | `best` Success |
|---|---:|---:|---:|---:|
| **`exp5b2_seed0`** | `63.5%` (`127/200`) | `0.5%` (`1/200`) | `63.5%` (`127/200`) | `0.5%` (`1/200`) |
| **`exp5b2_seed1`** | `69.0%` (`138/200`) | `0.0%` (`0/200`) | `69.0%` (`138/200`) | `0.0%` (`0/200`) |
| **`exp5b2_seed2`** | `65.5%` (`131/200`) | `0.0%` (`0/200`) | `65.5%` (`131/200`) | `0.0%` (`0/200`) |
| **Exp 5B-2 Mean ± std (`ddof=1`)** | **`66.00% ± 2.78%`** | `0.17% ± 0.29%` | **`66.00% ± 2.78%`** | `0.17% ± 0.29%` |
| **Exp 5B-1 Mean ± std (`ddof=1`)** | `71.83% ± 15.37%` | `0.00% ± 0.00%` | `72.50% ± 14.73%` | `0.50% ± 0.87%` |
| **Exp 4b Mean ± std (`ddof=1`)** | `70.00% ± 3.61%` | `1.17% ± 0.76%` | `67.50% ± 9.18%` | `0.50% ± 0.50%` |
| **Pooled `N=600` `gvis` Delta (`5B-2 − 5B-1`)** | `-5.83 pp` (`72/107`, `p=0.0108`) | `+0.17 pp` (`p=1.0`) | `-6.50 pp` (`64/103`, `p=0.00316`) | `-0.33 pp` (`p=0.625`) |

Explorer latest gvis SD is **5.5× tighter** (15.37 → 2.78 pp), but its mean falls to **66.00% ± 2.78%** (p=0.0108). Task discovery improves despite this standalone explorer regression.

### 9C. World-Model and Critic Health

| Run | `wm_loss` (final / last-2k) | `recon_loss` (final / last-2k) | `wm_kl_raw` (final / last-2k / med) | `wm_post_entropy` (final / last-2k / range) | `critic_loss` CE nats (final / last-2k) | `task_critic_V` (final / max) | `explorer_critic_V` (final / max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`exp5b2_seed0`** | `1.3313` / `1.3861` | `0.000423` / **`0.000501`** | `0.934` / `0.975` / `1.118` | `33.29` / `32.76` (`27.3–110.5`) | `0.7666` / `0.8053` | **`0.7040` / `0.8270`** (`< 1.0`) | `2.1652` / `2.4267` |
| **`exp5b2_seed1`** | `1.3190` / `1.4113` | `0.000371` / **`0.000529`** | `0.913` / `1.005` / `1.140` | `33.41` / `32.70` (`27.4–110.5`) | `0.7536` / `0.7497` | **`0.6832` / `0.8255`** (`< 1.0`) | `2.0497` / `2.4115` |
| **`exp5b2_seed2`** | `1.3063` / `1.3809`* | `0.000502` / `—` | `0.865` / `—` | `34.52` / `—` | `0.7725` / `0.7689`* | **`0.6889`** / `—`* (`< 1.0`) | `2.0558` / `2.4880`* |
| `exp5b1_seed0` | `1.6659` / `1.5264` | `0.001012` / `0.000637` | `1.310` / `1.161` / `1.237` | `43.07` / `42.24` (`23.9–110.9`) | `—` (MSE) | `0.6986` / `0.9272` | `2.4516` / `2.9957` |
| `exp5b1_seed1` | `1.7068` / `1.6136` | `0.000869` / `0.000792` | `1.370` / `1.254` / `1.350` | `41.59` / `40.83` (`28.6–110.9`) | `—` (MSE) | `0.7729` / `0.8047` | `2.6854` / `2.7496` |
| `exp5b1_seed2` | `1.5294` / `1.6379` | `0.000649` / `0.000703` | `1.166` / `1.301` / `1.401` | `41.51` / `43.11` (`33.1–110.9`) | `—` (MSE) | `0.6231` / `0.7088` | `2.3847` / `2.6756` |

*\*`seed_2` last-2k means and `explorer_critic_V` max are from the 250-update heartbeats in `seed_2/train.log` (`train_metrics.jsonl` was cut off by the 900s rsync timeout); final values come directly from `seed_2`'s printed `run_summary`.*


Last-2k pixel `recon_loss` averages **0.000515** over the complete s0/s1 logs: **−27.5%** versus the 5B-1 three-seed mean 0.000711 and **3.81× lower** than 4b's 0.001961. Coverage is unequal: s2's final recon is 0.000502 but its last-2k recon mean is unavailable. Three-seed last-2k `wm_loss` is **1.393**, with s2 estimated from heartbeats.

`wm_post_entropy` is **32.7–34.5 nats** (s0/s1 last-2k means through s2 final); s0/s1 last-2k `wm_kl_raw` is **0.98–1.01 nats**. Final `task_critic_V` clusters at **0.683–0.704**; maximum **0.827 < 1.0** covers 40,000 complete s0/s1 updates, not an unobserved full s2 trajectory. These diagnostics are consistent with calibration, rather than a formal calibration test.

Replay success averages **41.0%** (37.2 / 47.2 / 38.6% by seed), versus 33.5% in 5B-1; task-only / handoff means are 47.0% / 48.3%. Standard N=100 final success is 69.3% greedy / 72.7% stoch, distinct from held-out results.

### 9D. Target Success Criteria and Mechanistic Diagnosis

*(Note: Target criteria below were set in the run plan before executing Exp 5B-2, but were not committed in git prior to the run.)*

| Target Criterion | Target | Exp 5B-1 Result | **Exp 5B-2 validation result** | Validation status |
|---|---|---|---|---|
| **1. Held-Out `latest greedy` Mean** | `> 68.0%` | `63.33%` | **`70.00%`** (`+6.67 pp`, `69.0 / 71.5 / 69.5%`) | **MET** (`+2.00 pp` margin) |
| **2. Cross-Seed SD (`latest greedy`, `ddof=1`)** | `< 10.0%` | `14.15%` | **`1.32%`** (`10.7×` tighter) | **MET** |
| **3. Every Seed Above Floor** | `3/3 > 60.0%` | `1/3` (`79.0 / 51.5 / 59.5%`) | **`3/3 >= 69.0%`** (`69.0 / 71.5 / 69.5%`) | **MET** |
| **4. Goal Conversion (`succ\|gvis`)** | `>= 90.0%` | `92.0%` | **`95.5%`** greedy / **`95.1%`** stoch (`3/3 >= 94.3%`) | **MET** |
| **5. Task Goal Discovery (`gvis`)** | `> 72.0%` | `68.7%` greedy / `70.7%` stoch | **`73.3%`** greedy / **`77.8%`** stoch | **MET** |
| **6. Critic Calibration (`task_critic_V`)** | `< 1.0` | `0.62–0.77` (max `0.927`) | **`0.68–0.70`** (max **`0.827`**) | **MET** |

**All 6 target criteria were met on validation seeds 100..299**, with the critic coverage limitation above (`s0/s1` complete logs; `s2` via heartbeats/final). Greedy SD falls **10.7×** from ±14.15% to ±1.32% (a ratio of standard deviations, not variances). All three seeds select their final checkpoint (**3/3 best == latest at 100k**); no best-to-final decline is observed in this pack. Best-greedy improvement over 5B-1 remains inconclusive (`+4.17 pp`; within-checkpoint `p=0.0951`), and `seed 0` regresses (`79.0% → 69.0%`) even as the weaker seeds improve (`+12.5 pp` / `+10.0 pp` on `best`, `+20.0 pp` / `+10.0 pp` on `latest`).

**Sealed replay, 2026-12-08.** On seeds 1000..1199, greedy success fell **70.0% → 66.0% (−4.0 pp)** and stochastic success fell **74.0% → 69.5% (−4.5 pp)**. Five of six checkpoint-policy scores fell. The replay misses two validation targets. Criterion 1 has a −2.0 pp margin (66.0% greedy vs a 68% threshold). Criterion 5 has a −2.5 pp margin (69.5% greedy goal visibility vs 72%). Greedy discovery fell from 73.3%, while conversion given visibility moved from 95.5% to 94.9%. Sealed greedy SD was 3.61 pp, compared with 1.32 pp on validation. The 10.7× ratio above compares two validation cohorts. Criterion 6 uses historical critic logs. Across individual checkpoints, the 95% binomial intervals for the split changes include zero. Reusing validation across four rounds may have favored those seeds. [Episode uncertainty and per-checkpoint results](docs/replays.md)

Task held-out gvis rises from **62.3 / 63.7%** (4b greedy / stoch) through **68.7 / 70.7%** (5B-1) to **73.3 / 77.8%** (5B-2). Conditional conversion rises from **75.5 / 75.5%** through **92.0 / 93.5%** to **95.5 / 95.1%**. These are per-seed means; multiplying the means need not exactly reproduce mean success. The plot uses held-out `N=200` gvis throughout; standard `N=100` evaluation is reported separately.

Approximately **87% of remaining failures are goal_never_visible**: 160/180 greedy failures (88.9%) and 133/156 stoch failures (85.3%), combined 293/336 (87.2%). Visible-goal conversion is already **95.1–95.5%**, leaving discovery as the main ceiling. Sharper reconstruction and steadier critics accompany improved task search; this bundled run cannot prove which architectural component caused it.

### 9E. Sync Recovery and Evidence Limits

The default `rsync_timeout_seconds: 900` timed out mid-`seed_1` while downloading about **10.5 GB** of checkpoints (including intermediate `dreamer_env_steps_*.pt` milestones) and replay files. A targeted rsync excluding intermediate milestones recovered **100% of seed_0 and seed_1**, plus seed_2's `dreamer_best.pt`, `resolved_config.yaml` and complete `train.log`. Seed_2's `metrics/*.jsonl` and redundant `dreamer_latest.pt` copy were cut off.

Seed_2's recovered best checkpoint has **is_final=True**, **env_steps=100,077**, **wm_upd=20,000**, **ac_upd=19,500** (explorer updates 20,000). It supplies both best and latest evaluations above. Bit-for-bit equality between best/latest model, task actor-critic, explorer actor-critic and ensemble weights was verified on **seed_0 and seed_1**, where both copies exist. Seed_2 equivalence follows final-checkpoint metadata and zero intervening updates, rather than a direct comparison to its missing latest file. All three seeds achieved their selected best at the final step.

Future packs should increase sync time and exclude intermediate milestones.

![Method progression through Exp 5B-2](plots/dreamer_method_comparison.png)

![Exp 5B-2 stabilization and held-out mechanism](plots/dreamer_exp5b2_dreamerv3.png)

---

## 10. 3× GPU-Packed Concurrent RunPod Execution

To accelerate multi-seed confirmation without scaling GPU spend linearly, `minidreamer.remote.runpod` was extended with `--job name:config:seed` (repeatable) and `--seeds 0,1,2` plus `--threads-per-job` to pack multiple independent 100k runs onto **one** RTX 4090 SECURE pod (`$0.89/hr`).

| Pack & Job (3-Way Concurrent RTX 4090) | Seed | Env Steps | Wall Time | `joint_updates_per_sec` | Throughput Retention | Exit / NaNs |
|:---|---:|---:|---:|---:|---:|---:|
| **Exp 4b / Base Pack** (`15 vCPU`, `86 GB RAM`, **`$1.47` = `$0.49/run`**) | | | `99.3 min` pod | | | |
| ↳ `exp4b_seed1` | `1` | `100,008` | `89.1 min` (`5,343.6 s`) | `4.330` | **`98.3%`** *(vs. `4.406` single-job)* | `0` / `0` |
| ↳ `exp4b_seed2` | `2` | `100,021` | `89.8 min` (`5,386.2 s`) | `4.308` | **`97.8%`** *(vs. `4.406` single-job)* | `0` / `0` |
| ↳ `baseline_seed1` | `1` | `100,096` | `80.7 min` (`4,839.3 s`) | `4.905` | `70.3%` *(vs. `6.975` single-job)* | `0` / `0` |
| **Exp 5B-1 Pack** (`21 vCPU`, `41 GB RAM`, **`$1.63` = `$0.54/run`**) | | | `109.9 min` pod | | | |
| ↳ `exp5b1_seed0` (`15.51M` params) | `0` | `100,061` | `94.0 min` (`5,642.4 s`) | `3.991` | **`92.4%`** *(vs. `4.32` Exp 4b pack)* | `0` / `0` |
| ↳ `exp5b1_seed1` (`15.51M` params) | `1` | `100,065` | `93.1 min` (`5,588.7 s`) | `3.995` | **`92.5%`** *(vs. `4.32` Exp 4b pack)* | `0` / `0` |
| ↳ `exp5b1_seed2` (`15.51M` params) | `2` | `100,004` | `93.4 min` (`5,601.6 s`) | `3.992` | **`92.4%`** *(vs. `4.32` Exp 4b pack)* | `0` / `0` |
| **Exp 5B-2 Pack** (`16 vCPU`, `125 GB RAM`, **`$2.05` = `$0.68/run`**) | | | `137.9 min` pod | **`3.131` mean** | **`78.4%`** *(vs. `3.993` Exp 5B-1 pack)* | |
| ↳ `exp5b2_seed0` (`14.79M` params) | `0` | `100,037` | `116.8 min` (`7,007.0 s`) | `3.162` | **`79.2%`** *(vs. `3.993` Exp 5B-1 pack)* | `0` / `0` |
| ↳ `exp5b2_seed1` (`14.79M` params) | `1` | `100,027` | `117.6 min` (`7,058.1 s`) | `3.106` | **`77.8%`** *(vs. `3.993` Exp 5B-1 pack)* | `0` / `0` |
| ↳ `exp5b2_seed2` (`14.79M` params) | `2` | `100,077` | `117.8 min` (`7,067.5 s`) | `3.126` | **`78.3%`** *(vs. `3.993` Exp 5B-1 pack)* | `0` / `0`* |

*Seed 2 NaN coverage uses all 77 heartbeats and the final summary; complete per-update logs were not recovered (Section 9E).*

- **Cost Efficiency:** Exp 4b 3-way packing cut cost **`3.08×`** (`$1.47` total = **`$0.49 / run`** vs. `$1.51` single-job) while retaining **`98%`** of single-job throughput. Exp 5B-1's `2.53×` larger discrete RSSM (`15.51M` vs. `6.12M` params) completed all 3 seeds in **`109.9 min`** (`98.8 min` upload+training + `10.4 min` sync) for **`$1.63` total (`$0.54 / run`, `+10.7%`)** at **`3.993 ups`** (`92.4%` of Exp 4b pack speed). Exp 5B-2 completed in **`137.9 min`** for **`$2.05` total (`$0.68/run`)** at **`3.131 ups`** (`78.4%` of Exp 5B-1 pack speed). Every synced checkpoint loaded cleanly under `weights_only=True`, and `active_pods == 0` was verified post-run for all three packs.

---

## 11. Frozen Reference Baseline (`seed=0`, Historical Record)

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

## 12. Tracked Figures & Artifact Paths

- **MiniDreamer, Exp 4/4b/5B-1/5B-2 & World-Model Grounding Plots** (generated by `scripts/generate_dreamer_plots.py`):
  - [plots/dreamer_method_comparison.png](plots/dreamer_method_comparison.png)
  - [plots/dreamer_exp5b1_discrete_rssm.png](plots/dreamer_exp5b1_discrete_rssm.png)
  - [plots/dreamer_exp5b2_dreamerv3.png](plots/dreamer_exp5b2_dreamerv3.png)
  - [plots/dreamer_exp4_vs_exp4b_diagnosis.png](plots/dreamer_exp4_vs_exp4b_diagnosis.png)
  - [plots/dreamer_fourrooms_learning_curve.png](plots/dreamer_fourrooms_learning_curve.png)
  - [plots/reconstruction_examples.png](plots/reconstruction_examples.png)
- **Frozen Baseline Plots** (generated by `scripts/generate_results_plots.py`):
  - [plots/learning_curves.png](plots/learning_curves.png)
  - [plots/success_rate_vs_env_steps.png](plots/success_rate_vs_env_steps.png)
  - [plots/model_error_vs_rollout_horizon.png](plots/model_error_vs_rollout_horizon.png)
- **Local Gitignored Artifacts:**
  - Frozen baseline: `artifacts/world_model/` (`checkpoints/world_model_latest.pt`, `metrics/planner_eval_latest_clean.json`, `replay/`)
  - PPO baseline: `artifacts/ppo/` (`checkpoints/ppo_latest.zip`, `metrics/run_summary.json`)
  - Online `100k` Dreamer Baseline (`seed=0`, RunPod RTX 4090): `artifacts/dreamer_fourrooms_runpod/dreamer-fourrooms-100k-20261203T115127Z/`
  - Exp 4 Coupled Plan2Explore (`seed=0`, RunPod RTX 4090): `artifacts/dreamer_fourrooms_exp4_100k_runpod/`
  - Exp 4b Decoupled Plan2Explore (`seed=0`, RunPod RTX 4090): `artifacts/dreamer_fourrooms_exp4b_100k_runpod/`
  - 3× GPU-Packed Multi-Seed Pack (`exp4b_seed1`, `exp4b_seed2`, `baseline_seed1`): `artifacts/dreamer_fourrooms_3seed_pack_runpod/`
  - Exp 5B-1 3× GPU-Packed Discrete `32×32` Categorical RSSM Pack (`seed_0`, `seed_1`, `seed_2`): `artifacts/dreamer_fourrooms_exp5b1_3seed_runpod/`
  - Exp 5B-2 3× GPU-Packed DreamerV3 Stabilization Pack (`seed_0`, `seed_1`, `seed_2`): `artifacts/dreamer_fourrooms_exp5b2_3seed_runpod/`

## 13. Move 3b: DoorKey-8x8 Zero-Retune Transfer & N=200 Behavioural Counterfactuals

### Registered endpoint: fresh seeds 3, 4, 5 only

The [amendment](docs/preregistrations/move3b_doorkey_8x8_amendment.md) was committed at `24c5dee51d7327a6d5f33c74cc169a7e2fb08279` before launch. The completed pack trained from `ec59cec256ff7fa733f8cec7beb6b7969c3d3fe8`, using the frozen [DoorKey-8x8 config](configs/dreamer/doorkey_8x8_exp5b2_zero_retune.yaml) and inherited Exp 5B-2 settings. Zero retuning retains the preregistered forced bootstrap-policy substitution: random fallback enables pickup/toggle required by DoorKey. MiniDreamer is a Dreamer-style agent with selected DreamerV3 stabilization components, not full official DreamerV3.

Each `dreamer_latest.pt` was evaluated on CPU with the standalone task policy, **N=200 episodes, held-out seeds 100..299**, native 640-step limit, greedy primary and stochastic secondary. All three jobs reached the 100k step budget with normal overshoot, no censoring, retry, or top-up. Best and latest model/actor weights were bit-identical for each seed, so duplicate best evaluation was skipped. **Pilot seed0 is excluded from all headline aggregates.**

| Policy | Mean success ± sample SD (ddof=1), n=3 | Seeds >30% | Registered verdict |
|:---|---:|---:|:---|
| Greedy, primary | **72.67% ± 30.99 pp** | 3/3 | **Clear zero-retune transfer** |
| Stochastic | **87.33% ± 21.94 pp** | 3/3 | **Clear zero-retune transfer** |

Both means exceed 50%, with all three seeds above 30%. The greedy spread is **31.0 pp**, and seed4 remains at **39% greedy / 62% stochastic**: the threshold verdict does not establish reliability across a broader task family. The uniform random policy won **3/200 (1.5%)** on validation seeds 100..299 at the native 640-step limit. Exploration latency varies substantially; the first post-bootstrap winning collection batches ended at the steps below (these are not exact first-win episode steps).

| Seed | Latest steps | Bootstrap wins | First post-bootstrap winning batch end | Final replay wins / episodes | Final WM loss | Numeric / log NaN or Inf |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 100,020 | 1 | 51,430 | 427/545 | 1.388978 | 0/0 |
| 4 | 100,492 | 1 | 34,231 | 24/174 | 1.243148 | 0/0 |
| 5 | 100,092 | 0 | 71,786 | 148/280 | 1.455964 | 0/0 |

| Seed | Policy | Wins / 200 | Success | Mean return | Key pickup | Door opening | Goal visible | Success given visible | Mean length | V_task |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | greedy | 200 | 100.0% | 0.971312 | 100.0% | 100.0% | 100.0% | 100.000% | 20.40 | 0.889908 |
| 3 | stoch | 200 | 100.0% | 0.969527 | 100.0% | 100.0% | 100.0% | 100.000% | 21.67 | 0.886295 |
| 4 | greedy | 78 | 39.0% | 0.375305 | 100.0% | 44.5% | 44.5% | 87.640% | 400.85 | 0.700055 |
| 4 | stoch | 124 | 62.0% | 0.553020 | 100.0% | 69.5% | 69.5% | 89.209% | 290.83 | 0.716610 |
| 5 | greedy | 158 | 79.0% | 0.760426 | 99.5% | 96.5% | 96.5% | 81.865% | 155.43 | 0.885117 |
| 5 | stoch | 200 | 100.0% | 0.930208 | 100.0% | 100.0% | 100.0% | 100.000% | 49.63 | 0.879494 |

After the initial RTX 4090 stockout, the owner explicitly authorized cross-GPU fallback, a deviation from the amendment's hardware restriction. The first RTX 4090 rung in the successful invocation was actually allocated: pod `wlvueplcq0d773`, **$0.89/hour**, **7,208.925 seconds** allocation, **~$1.78 estimated spend** ($1.782206495). No A5000/A40 was used. This is a ledger-duration estimate, not an invoice-confirmed charge. The report records one invocation, zero retries, zero Colab calls, verified teardown, zero active instances and zero open ledger entries afterward. GPU telemetry averaged 74.625% across 224 unweighted samples including idle/startup. All 25 synced files initially had mode 0666 and were corrected locally to 0600; no replay was synced. This documentation/upload close-out spends **$0 GPU** and makes no RunPod/Colab calls.

### What held-out means here

DoorKey-8x8 has **20,400 distinct full start states** (agent cell/heading, key and door), **300 distinct (key, door) layouts**, **20 wall/door configurations**, and a **fixed goal cell**. Held-out seeds test start-state recombinations, not 200 strictly unseen layouts. Fable's pilot seed0 audit found **177/200 novel start states**, but **178/200 (~89%) seen key/door layouts** and 200/200 seen wall/door configurations; its 22 new key/door arrangements were all solved. These are pilot overlap counts, not measured overlap for seeds 3–5. Sub-goals are usually inside the 7×7 view, so this is limited generalization within a small factored family. Episodes longer than imagination horizon 15 are an observation consistent with value bootstrapping, not a discovery about the algorithm.

### Separate wall-capped Colab pilot and supplementary 6×6

The earlier four-job L4 pack at `328fae3c2a6c1e3943573b73207ca7011e86724c`, session `minidreamer-colab-20261207T172317Z`, is **endpoint incomplete; Clear vs Partial undetermined**. Hardware deviated from RTX 4090 to L4; the 240-minute cap reserved 15 minutes for sync, stopping jobs at 225 minutes. Total allocation was 234.49 minutes / **9.80 CU**, status `budget_stopped`, exit 1, teardown verified. Failing agents take 640-step episodes, so slower learning caused slower collection/evaluation and outcome-dependent censoring. No mean/SD is computed across mismatched checkpoint steps, and no pilot observation enters the fresh-pack aggregate. Seed1's 8.5% stochastic result is near its early untrained level, not evidence of partial learning. Replay was not retained, so faithful resumption is impossible; replacing only censored seeds would select on outcome.

| Pilot job | Training steps reached | Evaluated checkpoint steps | Greedy wins | Stochastic wins | Status |
|:---|---:|---:|---:|---:|:---|
| 8×8 seed0 | 100,015 | 100,015 (latest) | 200/200 (100%) | 200/200 (100%) | Complete |
| 8×8 seed1 | 91,565 | 86,048 (newest synced) | 1/200 (0.5%) | 17/200 (8.5%) | Wall-censored |
| 8×8 seed2 | 93,959 | 91,578 (newest synced) | 122/200 (61%) | 150/200 (75%) | Wall-censored |
| 6×6 seed1, supplementary | 100,028 | 100,028 (latest) | 200/200 (100%) | 200/200 (100%) | Complete |

The supplementary 6×6 seed1 had **zero late 90k stall**, mean length **12.48 greedy / 13.79 stochastic**, mean return **0.9688 / 0.9655**, and key pickup, door opening, goal visibility and success given visibility all **100%**. Its mean `V_task` was **0.9335 / 0.9328**. The evaluation contains **178/200 (~89%) repeated full start states** in a space of only 816 starts and 36 key/door layouts; it is not strong evidence of unseen-layout generalization. Pilot 8×8 seed0 mean lengths were **20.55 / 21.59**.

### N=200 behavioural counterfactuals: the value meter's blind spot

The [machine-readable results](results/doorkey_counterfactual_n200.json) and [CPU evaluator](scripts/eval_doorkey_counterfactuals.py) diagnose the saved **pilot 6×6 seed1 and 8×8 seed0** latest checkpoints, not seeds 3–5. Evaluator implementation: `abc2c2f22723c288c5fc0d811df5b90897d48baf`; portable-path/Inspector corrections: `bafd005006ed723d9eb91e4d691842c004930c2d`; merged source: `ec59cec256ff7fa733f8cec7beb6b7969c3d3fe8`.

All conditions use N=200 seeds 100..299, deterministic greedy actions/posteriors on CPU. **Protocol deviations:** persistent interventions stop at 200 actions, versus native limits 360/640; `normal_native` is the separate native-limit baseline. Keyless worlds stop at 60 actions, not the native limit. Placebos use a compact non-object patch; teleport uses the first lexicographic empty left-room cell at Manhattan distance ≥2, rather than the amendment's unrestricted row-major destination. `memory_hold` activates and holds `mask="yellow"` after two consecutive unmasked key sightings, masking all yellow pixels (both key and yellow door) through the end of the episode, rather than masking only the uncollected key and keeping the door visible. Interpret effects within these tested horizons and implementations.

| Environment | Condition | Wins / 200 | Key picked / 200 | Door opened / 200 | Mean steps |
|---|---|---:|---:|---:|---:|
| MiniGrid-DoorKey-6x6-v0 | normal_native | 200 | 200 | 200 | 12.480 |
| MiniGrid-DoorKey-6x6-v0 | normal | 200 | 200 | 200 | 12.480 |
| MiniGrid-DoorKey-6x6-v0 | persistent_yellow_pre_pickup | 7 | 7 | 7 | 195.200 |
| MiniGrid-DoorKey-6x6-v0 | persistent_yellow_post_pickup | 110 | 200 | 110 | 96.325 |
| MiniGrid-DoorKey-6x6-v0 | persistent_green_whole_episode | 0 | 200 | 200 | 200.000 |
| MiniGrid-DoorKey-6x6-v0 | persistent_placebo_whole_episode | 198 | 198 | 198 | 14.555 |
| MiniGrid-DoorKey-6x6-v0 | memory_hold | 99 | 115 | 99 | 106.830 |
| MiniGrid-DoorKey-6x6-v0 | teleport | 200 | 200 | 200 | 14.725 |
| MiniGrid-DoorKey-6x6-v0 | keyless | 0 | 0 | 0 | 60.000 |
| MiniGrid-DoorKey-8x8-v0 | normal_native | 200 | 200 | 200 | 20.550 |
| MiniGrid-DoorKey-8x8-v0 | normal | 200 | 200 | 200 | 20.550 |
| MiniGrid-DoorKey-8x8-v0 | persistent_yellow_pre_pickup | 0 | 0 | 0 | 200.000 |
| MiniGrid-DoorKey-8x8-v0 | persistent_yellow_post_pickup | 58 | 200 | 58 | 150.350 |
| MiniGrid-DoorKey-8x8-v0 | persistent_green_whole_episode | 0 | 200 | 200 | 200.000 |
| MiniGrid-DoorKey-8x8-v0 | persistent_placebo_whole_episode | 125 | 197 | 125 | 88.505 |
| MiniGrid-DoorKey-8x8-v0 | memory_hold | 25 | 25 | 25 | 177.120 |
| MiniGrid-DoorKey-8x8-v0 | teleport | 200 | 200 | 200 | 24.090 |
| MiniGrid-DoorKey-8x8-v0 | keyless | 0 | 0 | 0 | 60.000 |

Every count in the table is out of 200; memory-hold cohort outcomes include episodes that picked up before intervention activation. Yellow masking continues after pickup, so the 6×6 cohort has 115/200 pickups but only 99/200 door openings and wins. After **two unmasked posterior updates with consecutive key sightings**, still-uncollected keys were eligible: memory hold picked up **19/104 (6×6)** and **0/175 (8×8)**. Teleport picked up at the new cell **104/104** and **175/175**, with **200/200 full-cohort wins** on each size; **44/104** and **56/175** also visited the old cell, so these events are not competing outcomes.

Persistent green masking gives **0/200 wins despite 200/200 door openings** on both sizes. Persistent yellow pre-pickup gives **7/200 and 0/200**; yellow also includes door pixels. Persistent post-pickup yellow reduces success to **110/200 and 58/200**, exposing dependence that a single-frame probe understates. The **125/200 8×8 placebo** outcome is a substantial drop (6×6: 198/200), limiting how much of the full yellow-mask loss can be assigned specifically to colour/object identity. Placebos match pixel area, not luminance or shape; persistent areas are 60/56 pixels, rounded from eligible normal frames, while single-step controls match each edit exactly.

In keyless worlds, mean `V_task` over steps 0..59 stays **0.832987 (6×6) / 0.777356 (8×8)**. The critic has never seen an unsolvable episode and predicts search-like value even with no possible success. Fable's first-observation test also found small deltas without prior memory: the memory explanation for small ΔV was falsified. Persistent failure falsifies the earlier position-based green-goal interpretation. Do not rank object importance by single-step ΔV or ratios with near-zero denominators: use persistent-mask behaviour and action shifts together.

| Key-only single-step probe | Frames | Mean ΔV_task | Greedy action flips | Mean action TV |
|:---|---:|---:|---:|---:|
| 6x6 yellow mask | 193 | -0.019916 | 40.415% | 0.427833 |
| 6x6 placebo | 193 | 0.001228 | 2.073% | 0.025352 |
| 6x6 true key deletion | 193 | -0.019921 | 41.969% | 0.435626 |
| 8x8 yellow mask | 444 | -0.030820 | 62.162% | 0.580147 |
| 8x8 placebo | 444 | 0.000446 | 2.928% | 0.035633 |
| 8x8 true key deletion | 444 | -0.030936 | 61.937% | 0.579974 |

Key-only means key visible, door absent; zero-pixel edits and terminal frames are excluded. True key deletion rerenders the environment with identical incoming recurrent state and action, then restores it. The near-identical key-only effects support mask/deletion parity; common flips leave pickup or forward for turns. All frame strata and action transitions remain in the JSON; the earlier six-frame door-only control cannot establish key-specificity on its own.

The [live six-episode Dream Inspector](https://alpatrykos.github.io/minidreamer/) includes DoorKey-8×8 109/102, DoorKey-6×6 104, and FourRooms 108/100/106 with preserved [FourRooms deep links](https://alpatrykos.github.io/minidreamer/?ep=108&step=29&erase=1). **“Hold mask for whole episode”** shows recorded DoorKey yellow/green trajectories capped at 80 steps, distinct from the 200-action evaluation above. Inspect action changes alongside values. See the [field guide](docs/world_model_field_guide.md#when-the-microscopes-own-value-meter-misleads) and [waste-log engineering lessons](docs/waste_log/README.md).

### Published checkpoints and integrity

Uploaded the three completed latest checkpoints to [PatrykT/minidreamer at commit `ec158d2d0c7a87112b226c8601a51e593d7f8695`](https://huggingface.co/PatrykT/minidreamer/commit/ec158d2d0c7a87112b226c8601a51e593d7f8695). Each local file was opened read-only, SHA-256 hashed, and compared with the remote LFS SHA-256 and size at that immutable revision: **3/3 match**, each **170,269,789 bytes**. Local artifacts remain intact.

| Seed | Verified remote path | Local = remote SHA-256 |
|---:|:---|:---|
| 3 | [`artifacts/dreamer/doorkey_8x8_seeds345/seed_3/checkpoints/dreamer_latest.pt`](https://huggingface.co/PatrykT/minidreamer/blob/ec158d2d0c7a87112b226c8601a51e593d7f8695/artifacts/dreamer/doorkey_8x8_seeds345/seed_3/checkpoints/dreamer_latest.pt) | `06e2a1323b9c3e8a850979787b4731d542a4a90982ae2c5c529447fcec7079ba` |
| 4 | [`artifacts/dreamer/doorkey_8x8_seeds345/seed_4/checkpoints/dreamer_latest.pt`](https://huggingface.co/PatrykT/minidreamer/blob/ec158d2d0c7a87112b226c8601a51e593d7f8695/artifacts/dreamer/doorkey_8x8_seeds345/seed_4/checkpoints/dreamer_latest.pt) | `d5acee10cef87e3451b6d1d01501c102058620788dcb54cf21d875f7fe855a95` |
| 5 | [`artifacts/dreamer/doorkey_8x8_seeds345/seed_5/checkpoints/dreamer_latest.pt`](https://huggingface.co/PatrykT/minidreamer/blob/ec158d2d0c7a87112b226c8601a51e593d7f8695/artifacts/dreamer/doorkey_8x8_seeds345/seed_5/checkpoints/dreamer_latest.pt) | `b99ade4d32373372875ff9442a705781aa377894132698829fd53dbde94a5682` |

The behavioural checkpoints are separately identified in the JSON: 6×6 seed1 SHA-256 `be8f16700adf7692886394a306bb35325dd873d0f8fd93c544887995cdd82099`; pilot 8×8 seed0 SHA-256 `1c14fa2fbc80a8f272ac521a7f96f925b5c0e367391da6a81642cb84236105f4`. They are not members of this upload or the new headline.
