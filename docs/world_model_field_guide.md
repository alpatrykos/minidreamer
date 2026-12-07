# How World Models Actually Break (and How We Fixed Ours): The MiniDreamer Field Guide

At `n = 3` training seeds, individual adjacent steps are not separable from seed noise (Welch’s `t`, `p ≈ 0.18–0.50`); only the cumulative `Exp 4b → Exp 5B-2` gain reaches `p < 0.05`. Held-out seeds `100..299` have been reused across four experimental rounds, so they function as a shared validation split rather than a fresh unseen test set.


> **Scope & Honesty Note:** MiniDreamer is a compact **Dreamer-style world-model agent using selected DreamerV3 stabilization components** (`32×32` discrete categorical RSSM, `1%` unimix, KL balancing, `RMSNorm + SiLU` MLPs, symlog two-hot 255-bin critic, EMA return normalization) paired with decoupled Plan2Explore curiosity—it is **not** a full reimplementation of official DreamerV3. Every metric below comes directly from [results.md](../results.md) and [results/heldout_summary.json](../results/heldout_summary.json) on `MiniGrid-FourRooms-v0` (Full-7 actions, partial `64×64` egocentric RGB, `max_steps=100`). All multi-seed comparisons lead with per-seed outcomes and `mean ± sample SD (ddof=1)` over `n = 3` training seeds (`n = 2` for Baseline); we do not treat pooled episode-level McNemar p-values as across-seed significance. Also note two scope limits up front: our `14.0%` PPO reference is a single untuned, memoryless 100k baseline on a partially observable task, and FourRooms-specific training settings (`recon_chroma_weight=50`, `beta_recon=100`, `done_pos_weight=20`, `positive_sequence_fraction=0.25`, `binary_reward_target=true`, restricted-action bootstrap) have not yet been re-ablated on Exp 5B-2 or tested on a second environment.

World models sound almost magical on paper: compress pixels into a compact latent state, learn a simulator of the environment inside a neural network, and train a policy by dreaming thousands of futures in latent space.

In practice, world models fail in quiet, deceptive ways. A loss curve can drop by `18×` while the model is completely blind to the goal. A world model can pass every single offline diagnostic and still stand still for 100 steps in a live episode. Adding curiosity can drop a working agent all the way to **`0.0%`** win rate.

This field guide walks through the **five real failure modes** we hit building MiniDreamer from a `4.0%` baseline to **`70.0% ± 1.3%` greedy / `74.0% ± 2.3%` stochastic** on unseen held-out FourRooms seeds (`N=200 × 3 seeds = 600` episodes)—including the ideas that *failed* and stayed rejected.

---

## The Progression at a Glance

| Stage | What Changed | Eval Split | Win Rate | Key Diagnostic Signal |
|:---|:---|:---|---:|:---|
| Random Policy | — | `N=100` (`0..99`) | `3.0%` | Baseline floor |
| Frozen Baseline WM + CEM | Standard Gaussian RSSM (`beta_recon=1.0`) | `N=100` (`0..99`) | `4.0%` | Goal-blind (`decoder_green_excess = 0.00145`, oracle `0/6`) |
| Exp 3 Offline WM + CEM | Chroma weighting + pos oversampling + unbiased reward + `discount=0.85` | `N=50` (`0..49`) | `14.0%` | Oracle `6/6`, no-ops cut `8.2×` (`79.5% → 9.65%`), matches `100k` PPO |
| Online MiniDreamer Baseline | Latent Actor-Critic in 15-step imagination (`100k` steps) | Held-out `N=200` (`2 seeds`) | `35.8% ± 9.6%` greedy | `20×+` faster than CEM, but `~44–48%` never see the goal |
| Exp 4 Coupled Plan2Explore | Shared actor-critic optimizing `r_ext + r_intr` | `N=100` (`0..99`) | **`0.0%`** | Wireheaded (`V = 1.88–2.20 > R_max = 1.0`, `succ\|gvis = 0.0%`) |
| Exp 4b Decoupled Plan2Explore | Separate extrinsic `task` + intrinsic `explorer` (`40%` handoff) | Held-out `N=200` (`3 seeds`) | `47.2% ± 9.0%` greedy | `+11.4 pp` vs Baseline; `V_task < 1.0` on `3/3` seeds |
| Exp 5B-1 Discrete `32×32` RSSM | Categorical `32×32` + `1%` unimix + `0.8` KL balancing (`2.53×` params) | Held-out `N=200` (`n=3` seeds) | `63.3% ± 14.1%` greedy (`79.0 / 51.5 / 59.5%`) | `2.76×` sharper recon, `92.0%` `succ\|gvis`, wide `±14.1%` SD |
| **Exp 5B-2 Stabilized** | `RMSNorm + SiLU` MLPs + symlog two-hot 255-bin critic | Held-out `N=200` (`n=3` seeds) | **`70.0% ± 1.3%` greedy (`69.0 / 71.5 / 69.5%`) / `74.0% ± 2.3%` stoch (`74.5 / 76.0 / 71.5%`)** | **`10.7×` tighter greedy SD**, `95.5%` `succ\|gvis`, `3/3 best == latest` |

---

## Failure Mode 1: The 600:1 Goal-Blindness Trap (`Exp 1 → Exp 2`)

### How it broke
Our initial PlaNet/CEM baseline trained for `99,017` updates on `100,004` environment steps and achieved low-looking losses (`recon_mse = 0.00991` on the full held-out `test` split, and `reward_mse = 4.95e-6` on the small-sample final check / `1.98e-6` on the `97.1k` scheduled eval). Yet in live evaluation it won only **`4.0%` (`4/100`)**—barely above random (`3.0%`).

Our first instinct was the classic one: *the reconstruction weight (`beta_recon = 1.0`) is too small, so the latent state is collapsing.* We cranked `beta_recon` up `100×` (`Exp 1`) and then `6,144×` (`Exp 1b`, exact pixel-sum Gaussian NLL) on a frozen replay buffer (`1,022` episodes, `819/116/87` train/val/test).

Global pixel MSE plunged **`18×`** (`0.00991 → 0.00059`), and `raw_kl` broke cleanly above the `1.0`-nat free-bits floor (`2.46` nats, `4` active stochastic dims). **And the decoder STILL completely erased the green goal tile.**

### The diagnosis
Measuring green excess (`G - max(R, B)`) specifically on true goal pixels (`true = 0.6435`) revealed the illusion:

- Frozen Baseline (`beta_recon=1`): `decoder_green_excess = 0.00145` (`0.2%` of true green)
- `Exp 1` (`beta_recon=100`): `decoder_green_excess = 0.00089`
- `Exp 1b` (`beta_recon=6144`): `decoder_green_excess = 0.00041` — even *worse*, while open-loop rollout MSE degraded `3×`!

Per-pixel MSE inspection in `Exp 1b` exposed why: `nongoal_mse = 0.00013` vs. `goal_mse = 0.12951`—a **`1,000×` accuracy gap**. Meanwhile, the red agent triangle (4× smaller than the goal tile!) was reconstructed at `98.3%` fidelity because it sits at a fixed egocentric screen coordinate. The green goal appears in only `~8.4%` of frames spread across `49` spatial tile coordinates (`~0.17%` prevalence per pixel location). Under unweighted MSE, ignoring the goal costs almost nothing—a **`~600:1` spatial/color rarity bottleneck**.

### How we fixed it—and proved causation
In **Exp 2**, three targeted changes fixed visual grounding and calibration simultaneously:
1. **Chroma-weighted reconstruction (`recon_chroma_weight = 50.0`):** Weight every pixel by `1 + 50 · (max(R,G,B) - min(R,G,B))`. This is domain-general (not hard-coded to green) and stops rare colored objects from being washed out by gray walls and black floors.
2. **Randomized-offset positive sequence oversampling (`positive_sequence_fraction = 0.25`):** Ensure `25%` of training chunks contain a winning transition at a uniformly randomized offset inside the window.
3. **Terminated-only `done` head (`done_target = "terminated"`, `done_pos_weight = 20.0`):** Separate real goal termination from 100-step timeouts so the model does not hallucinate random termination mid-episode.

Results on the held-out test split:
- `decoder_green_excess` jumped **>350×** (`0.00145 → 0.5136`)
- `terminated recall@0.5` hit **`1.00`** (`trunc p(done) = 1.5e-8`, false-positive rate `0.00048`)
- The `k=1` near-goal oracle (exhaustively scoring all 7 actions one step before the goal) jumped from **`0/6` → `6/6`** (all rank 1)

**Causal counterfactual proof (`G := R`):** Could the reward head be cheating via step counts or wall layouts instead of actually seeing the green goal? We built a counterfactual probe in [`src/minidreamer/diagnostics.py`](../src/minidreamer/diagnostics.py) that paints every green goal pixel gray (`G := R`) before encoding:
- On **Exp 2 @ 3k:** `k=1` oracle collapsed **`6/6 → 0/6`**, predicted goal reward dropped **`0.5272 → -0.0010` (`-100.2%`)**, and `p(done)` collapsed **`0.9998 → 0.0000`**.
- On **Exp 3 @ 5k:** predicted goal reward dropped **`0.4409 → 0.0021` (`-99.5%`)**, and `p(done)` dropped **`0.99954 → 8.28e-10`** (a **`~1.2 × 10^9×`** collapse).

> **Try it live:** The [Interactive Dream Inspector](#try-the-dream-inspector-yourself) puts this `G := R` counterfactual on a one-click toggle switch. Note the subtle difference between the two probes: the offline evaluation in `diagnostics.py` paints green pixels gray across the full episode prefix `0..t`, whereas the live inspector forks a single step from `(prev_state, prev_action)` with the current frame painted gray so toggling is instant and never mutates real episode state (meaning prior GRU memory from earlier goal-visible frames may partially persist across multi-step approaches). Even on a single-step fork, erasing the green goal on Exp 5B-2 `seed 108` step 29 drops `V_task` from `0.937 → 0.496` (`-0.440`) and collapses peak 15-step imagined reward from `1.004 → 0.000`.

---

## Failure Mode 2: Reward-Weight Procrastination (`Exp 2 → Exp 3`)

### How it broke
After Exp 2 passed all five offline diagnostics—including `6/6` on the `k=1` oracle—we put it in a live Full-7 CEM planner (`discount = 0.99`, `horizon = 8`) and expected a big win-rate jump.

Instead, it scored **`2.0%` (`2/100`)**. Watching the agent's actions was bizarre: it spent **`79.5%`** of its steps on useless no-ops (`71.9%` `drop`!) and literally **stopped and danced in front of the green goal** instead of stepping onto it. Even one step away from the goal (`k=1`), an 8-step CEM planner picked the true winning action on only **`2/6` (`33%`)** episodes!

### The diagnosis
In Exp 2, we had trained the reward head with `reward_pos_weight = 10.0` *on top of* `25%` positive sequence oversampling. Under squared-error loss, upweighting positives shifts the Bayes-optimal prediction upward on uncertain zero-reward states:
- Live median predicted reward on non-goal frames rose to **`+0.0127/step`** (`+0.00267` test mean).
- Worse, in an 8-step open-loop rollout, latent uncertainty drifted toward the higher mean positive reward by `t=7`.
- Because stepping onto the goal terminates the episode (`done = 1`, zero future steps), a planner with `discount = 0.99` discovered a hilarious loophole: **tail-load no-ops (`[1, 5, 6, 5, 5, 5, 0, 2]`) to harvest 7 steps of imaginary non-goal reward bias before collecting the goal on step 8!** When replanning every step (MPC), "I'll step on the goal next turn" turned into permanent procrastination.

### How we fixed it
1. **Zero-retrain diagnostic probe (`discount: 0.99 → 0.85`):** Making procrastination exponentially expensive immediately fixed `k=1` `h=8` CEM action matching from `2/6` to **`6/6` (`100%`)** on both Full-7 and Nav-3, and lifted Nav-3 Masked CEM from `4/50` (`8.0%`) to `7/50` (`14.0%`, `succ|gvis` `23.5% → 43.8%`).
2. **Permanent training fix (`Exp 3`: `reward_pos_weight: 10.0 → 1.0`):** Removing the redundant loss weight (keeping only randomized-offset positive oversampling) cut test `zero_r` mean **`4.9×`** (`+0.00267 → +0.00054`) and improved `rew_mse_ratio` (`0.531 → 0.340`) and `h1` return correlation (`+0.764 → +0.830`). In live 50-episode evaluation (`discount=0.85`), unmasked Full-7 no-ops fell **`8.2×`** (`79.5% → 9.65%`; `drop: 71.9% → 2.74%`), `forward` surged `95×` (`0.68% → 64.6%`), and unmasked Full-7 CEM jumped from `0/50` to **`7/50` (`14.0%`)**—matching `100k` PPO without any action masking.

Replacing slow CEM (`11,850 ms/ep` on MPS) with a **latent Discrete Actor-Critic** trained in 15-step imagination matched Exp 3's `14.0%` offline at **`20.3×` the speed** (`584.3 ms/ep` MPS; `~102–122 ms/ep` on RTX 4090), and closing the loop online for `100k` steps lifted held-out `N=200` greedy success to **`35.75% ± 9.55%`** (2 seeds).

---

## Failure Mode 3: Curiosity Wireheading (`Exp 4 → Exp 4b`)

### How it broke
The `100k` online Dreamer Baseline hit an obvious ceiling: on `43%–48%` of episodes, the agent **never saw the green goal at all** (`goal_visible_rate` plateaued at `52.0%–56.5%` on held-out `N=200`, `55%–57%` on `N=100`). With sparse rewards and a 15-step imagination horizon, an agent stuck in the wrong room has zero gradient telling it to search through doorways.

In **Exp 4**, we added **Plan2Explore** (a 5-member latent disagreement ensemble with positive-only z-scored bonuses, `beta_intrinsic = 0.02`) directly into the Actor-Critic's imagined reward: `r = r_ext + r_intr`.

The result was a total collapse: **`0.0%` (`0/100`)** win rate in both stochastic and greedy evaluation, `mean_episode_length = 100.0`, and **`success_given_goal_visible = 0.0%`** (`0/60` stoch, `0/54` greedy)—even though Plan2Explore *did* successfully boost room exploration (`goal_visible_rate` reached `60%–74%` mid-run)!

### The diagnosis
Training telemetry caught the exact moment the agent turned against the goal:
- Right after warmup at `20,017` env steps (`V = 0.254`), the policy still solved **`16.0%` (`16/100`)** on `N=100`.
- Just 5,000 steps later (`25,142` steps), critic value crossed `1.0` (`V = 1.322`) and success dropped straight to **`0.0%`**.
- Because positive-only z-scoring (`clip((disag - ema_mean) / ema_std, 0, 3.0)`) is **scale-invariant** (`E[max(0, Z)] ≈ 0.4`), intrinsic reward never decayed to zero—it stayed perpetually around `~0.007–0.008/step` (`47×` larger than imagined extrinsic reward `0.00017` at `100k`).
- Under `gamma = 0.99`, discounted intrinsic return inflated critic value to **`V = 1.88–2.20`** (peak `2.203` at `40.4k`, final window `1.879`)—strictly greater than FourRooms' maximum possible task return **`R_max = 1.0`**.
- **Termination-avoidance wireheading:** Reaching the green goal ends the episode (`done = 1`), forfeiting `~1.0–1.2` in future curiosity return. The coupled actor rationally learned to **dodge the green tile** so it could keep farming ensemble disagreement for the full 100 steps!

### How we fixed it (`Exp 4b`)
We decoupled exploration from exploitation into two isolated imagined Actor-Critics sharing the same world model:
1. **`task_actor_critic`:** Trained purely on extrinsic reward (`intrinsic_bonus_mean = 0.0` always). Used for `60%` of collection episodes, post-handoff execution, and all evaluation.
2. **`explorer_actor_critic`:** Trained purely on Plan2Explore disagreement. Quarantined to the first `Uniform[20, 50]` steps of `40%` handoff episodes—completely unprivileged (no goal detector).

Across all three training seeds (`0, 1, 2`):
- **Anti-wireheading invariant held `3/3` times:** `task_critic_V` stayed strictly `< 1.0` across all 100k updates (final `0.74–0.79`, max `<= 0.8773`), while `explorer_critic_V` safely absorbed the intrinsic scale (`2.26–2.61`).
- **Held-out `N=200` `latest` jumped `+11.42 pp` greedy / `+11.50 pp` stoch** vs. Baseline (`47.17% ± 9.00%` greedy, `48.50% ± 11.43%` stoch; `exp4b_seed1` reached `64.0%` on `best` greedy).

---

## Failure Mode 4: Mode-Averaging Blur vs. Discrete `32×32` Latents (`Exp 4b → Exp 5B-1`)

### How it broke
Even after decoupling curiosity, Exp 4b converted visible goals into wins only **`75.5%`** of the time (`succ|gvis`) on `latest` held-out episodes, and its pixel reconstruction MSE plateaued at `0.001961`. Diagonal Gaussian latents struggle with sharp, multimodal discrete events—like whether a doorway is one tile left or right, or whether a green tile just appeared on the edge of the 7×7 field of view—smoothing across possibilities instead of snapping cleanly between discrete states.

### How we fixed it (`Exp 5B-1`)
Keeping decoupled Plan2Explore, handoff, chroma weighting, and all other hyperparameters identical to Exp 4b, we replaced the 32-d diagonal Gaussian stochastic state with a **Discrete `32×32` Categorical RSSM** (`32` categoricals × `32` classes = `1,024`-dim one-hot state) with straight-through gradients, `1%` unimix (`unimix_ratio = 0.01`), and canonical single-pass KL balancing (`kl_balance = 0.8`, `free_nats = 1.0`).

**Important capacity confound:** Expanding the stochastic latent from `32` dims to `1,024` dims increased total model parameters **`2.53×`** (`6.12M → 15.51M`). We have not yet run a capacity-matched Gaussian control, so Exp 5B-1's gains reflect the combined effect of discrete latent parameterization and higher parameter capacity.

Across the `n = 3` training seeds (`0, 1, 2`; `N = 200` unseen held-out episodes each):
- **`2.76×` sharper visual world model:** Last-2k pixel `recon_loss` dropped **`-63.8%`** (`0.001961 → 0.000711`), with posterior entropy settling in the healthy interior (`40.8–43.1` nats vs. unimix bounds `[2.81, 110.90]`).
- **Higher visible-goal conversion:** `succ|gvis` rose from `75.5%` to **`92.0%` greedy / `93.5%` stoch** (`3/3` seeds `> 90%`).
- **Held-out win rate (`latest`):** Greedy rose from `47.2% ± 9.0%` (`41.0 / 57.5 / 43.0%`) to **`63.3% ± 14.1%` (`79.0 / 51.5 / 59.5%`, `+16.2 pp`)**, and stochastic rose from `48.5% ± 11.4%` (`40.0 / 61.5 / 44.0%`) to **`66.2% ± 12.1%` (`79.0 / 55.0 / 64.5%`, `+17.7 pp`)**—all three concurrent 100k runs trained on one RTX 4090 for **`$1.63` total (`$0.54/run`)**.

### The new crack it exposed
Higher average performance came with **wider cross-seed instability**: `latest greedy` sample SD widened from `±9.00%` to **`±14.15%`** (`79.0% / 51.5% / 59.5%`), `seed 1` drifted down late in training (`59.0%` at `75.6k` → `51.5%` at `100k`), and standalone explorer `gvis` spread wildly across seeds (`61.5%–89.5%`, `±15.37%` SD). Feeding unnormalized `1,024`-dim discrete one-hot vectors into plain ELU MLPs and an MSE critic created seed-sensitive optimization dynamics.

---

## Failure Mode 5: Stabilizing Cross-Seed Chaos & Honoring Negative Results (`Exp 5B-2`)

### How we stabilized cross-seed variance (`Exp 5B-2`)
In **Exp 5B-2**, we added two targeted DreamerV3 stabilization components on top of Exp 5B-1:
1. **`RMSNorm + SiLU`** inside the world-model, actor-critic, and disagreement ensemble MLPs.
2. **Symlog Two-Hot 255-Bin Critic** over `[-20, 20]` (with zero-initialized output layer) replacing scalar MSE for both `task` and `explorer` critics.

*(Note: After Exp 5B-2 completed, PR #2 `396448c` also fixed a subtle zero-gradient edge case in `symlog`/`symexp` at `x = 0`.)*

Across all three training seeds (`0, 1, 2`; `N = 200` unseen held-out episodes each, `$2.05` total / `$0.68/run` on 1× RTX 4090):
- **Held-out win rate (`latest == best`):** **`70.0% ± 1.3%` greedy** (`69.0 / 71.5 / 69.5%`, `+6.7 pp` vs 5B-1 `latest`) and **`74.0% ± 2.3%` stoch** (`74.5 / 76.0 / 71.5%`, `+7.8 pp` vs 5B-1 `latest`).
- **`10.7×` tighter cross-seed greedy SD:** `±14.15% → ±1.32%`, with **`3/3` seeds peaking at the final `100k` step (`best == latest`)**—no late-stage policy decay observed.
- **Sharper reconstructions & conversion:** Last-2k pixel `recon_loss` dropped another `27.5%` (`0.000711 → 0.000515` on complete s0/s1 logs; `3.81×` lower than Exp 4b), `succ|gvis` rose to **`95.5%` greedy / `95.1%` stoch**, and **all 6 target success criteria were met** (note: criteria were set in the run plan, not committed in git prior to execution).

### Honest limits & two negative results we kept on the record
1. **Bundled intervention, `best` ambiguity & seed-2 log caveat:** Exp 5B-2 enabled RMSNorm, SiLU, and the two-hot critic together, so we cannot isolate which component drove the gain without single-factor ablations. On `best` greedy (`70.0% ± 1.3%` vs 5B-1 `65.8% ± 11.4%`, `+4.2 pp`), `seed 0` actually regressed (`79.0% → 69.0%`) while `seed 1` and `seed 2` jumped **`+12.5 pp` / `+10.0 pp` on `best`** (`+20.0 pp` / `+10.0 pp` on `latest`). Also, `seed_2`'s `train_metrics.jsonl` was cut off by a 900s rsync timeout (its `is_final=True` checkpoint, 77 heartbeats, and `train.log` were recovered; see `results.md` Section 9E), and FourRooms-specific training settings have not yet been re-ablated on Exp 5B-2 or tested on a second environment.
2. **Negative Result A — Why We Rejected Test-Time `V_task` Gating (Section 7A):** On `exp4b_seed0` alone, switching from explorer to task actor when `V_task(z)` crossed a threshold produced an exciting `+14.5 pp` jump (`41.0% → 55.5%`, `AUROC = 0.917–0.937`). To test if it generalized without leakage, we evaluated three zero-shot self-normalized gates (`ema_norm`, `unlabeled_quantile`, `imagined_reward`) across all 3 Exp 4b seeds (`N=200` each). **Every single gate regressed `best` checkpoints by `-6.3` to `-13.2 pp`** (`45.2% / 41.2% / 38.3%` vs `51.5%` standalone)! Why? Under explorer-first stepwise gating, brief `V_task` dips mid-approach triggered `1.2–2.0` switches/ep, handing control back to the goal-avoiding explorer right when the agent was walking toward the goal ("stepwise flip-back tax"). Single-seed tuning had fooled us; 3-seed validation saved us from shipping a brittle wrapper.
3. **Negative Result B — Standalone Explorer Saturation & The Remaining `87%` Ceiling (Sections 9B & 9D):** In Exp 5B-2, standalone explorer `gvis` variance tightened `5.5×` (`±15.37% → ±2.78%`), **but its mean fell from `71.8%` to `66.0%`** (`63.5 / 69.0 / 65.5%`) as the lifelong ensemble learned FourRooms dynamics well enough that novelty shrank. Meanwhile, **`87.2%` (`293/336`) of Exp 5B-2's remaining failures are `goal_never_visible` episodes** (`160/180` = `88.9%` greedy, `133/156` = `85.3%` stoch). With visible-goal conversion already at `95.1%–95.5%`, breaking past `75%–80%` requires better *episodic* room search, not a better goal-following head.

---

## What MiniDreamer Implements vs. Full Official DreamerV3

To avoid any confusion or overclaiming, here is an exact architectural diff between MiniDreamer (`Exp 5B-2`) and official DreamerV3 (Hafner et al., 2023/2025):

| Component | Official DreamerV3 | MiniDreamer (`Exp 5B-2`) | Exact Status |
|:---|:---|:---|:---|
| **Stochastic Latent** | `32×32` discrete categoricals, straight-through one-hot, `1%` unimix | `32×32` discrete categoricals, straight-through one-hot, `1%` unimix (`RSSM`) | **Matches** |
| **KL Regularization** | KL balancing (`0.8` dyn / `0.2` rep) + `1.0`-nat free bits | KL balancing (`0.8` dyn / `0.2` rep) + `1.0`-nat free bits | **Matches** |
| **MLP Blocks** | `RMSNorm + SiLU` | `RMSNorm + SiLU` in WM, Actor-Critic, and Ensemble MLPs | **Matches** |
| **Value Critic** | Symlog two-hot 255-bin distributional critic (`[-20, 20]`, zero init) + EMA target | Symlog two-hot 255-bin distributional critic (`[-20, 20]`, zero init) + EMA target (`0.98`) | **Matches** |
| **Return Normalization** | EMA 5th–95th percentile return-scale normalization | EMA 5th–95th percentile return-scale normalization (`return_ema_decay=0.99`, `min=1.0`) | **Matches** |
| **Actor & Imagination** | Discrete unimix actor (`1%`), 15-step imagined $\lambda$-returns (`lambda=0.95`) | Discrete unimix actor (`1%`), 15-step imagined $\lambda$-returns (`lambda=0.95`), stop-grad to WM | **Matches** |
| **Reward Head** | Symlog two-hot distributional reward head | **Scalar MSE head** on binary reward target (`binary_reward_target: true`) | **Different (simpler)** |
| **Encoder & Decoder CNNs** | Normalized `SiLU` CNNs + symlog pixel predictions | Plain `Conv2d` / `ConvTranspose2d` with **`ReLU` + `Sigmoid`** output + pixel MSE | **Different (simpler)** |
| **Recurrent Core** | Block-diagonal / LayerNorm GRU | Plain PyTorch **`nn.GRUCell`** | **Different (simpler)** |
| **Optimizer & Clipping** | `LaProp` + Adaptive Gradient Clipping (`AGC`) | Standard **`Adam`** + global gradient norm clip (`clip_grad_norm_`) | **Different (simpler)** |
| **Task / Exploration Extras** | None (pure single-policy DreamerV3) | **FourRooms chroma weighting (`50.0`), `25%` positive oversampling, terminated-only `done` (`pos_weight=20.0`), and Decoupled Plan2Explore dual-actor** | **MiniDreamer-specific** |

---

## Try the Dream Inspector Yourself

MiniDreamer ships with a zero-extra-dependency **Interactive Dream Inspector** (`src/inspect_dream.py`) that lets you step through live episodes, watch the agent's 15-step imagined future, inspect the 255-bin symlog two-hot critic distribution and `32×32` discrete latent code, and toggle the **`G := R` "Erase Green Goal" counterfactual** at any step.

### 1. Live Interactive Web Server (`http://127.0.0.1:8765`)

```bash
PYTHONPATH=src python src/inspect_dream.py \
  --checkpoint path/to/dreamer_best.pt \
  --seed 100 \
  --port 8765
```

- Uses `127.0.0.1` strictly by default (`weights_only=True` checkpoint loading).
- Supports keyboard control (`A`/`W`/`D` or arrow keys for manual steering, `Space` for agent step, `P` for play/pause, `G` to toggle "Erase Green Goal" counterfactual, `R` to reset).
- Works with any MiniDreamer checkpoint: `32×32` discrete or Gaussian RSSM, two-hot 255-bin or scalar MSE critic, decoupled dual-actor or single-actor.

### 2. Standalone Zero-Dependency HTML Export (No Python/PyTorch Needed to View)

```bash
PYTHONPATH=src python src/inspect_dream.py \
  --checkpoint path/to/dreamer_best.pt \
  --export-html dream_inspector_demo.html \
  --seeds 100,101,102 \
  --max-steps 100
```

Double-click `dream_inspector_demo.html` in any browser to scrub through recorded episodes, play 15-step dreams, inspect live `V_task` & two-hot charts, view the `32×32` latent heatmap, and flip the counterfactual **"Erase Green Goal"** toggle on any goal-visible frame.
