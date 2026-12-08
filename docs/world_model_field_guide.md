# The World-Model Field Guide

MiniDreamer is a **world-model microscope**: a compact PyTorch Dreamer-style agent, an interactive Dream Inspector, and a worked diagnostic case study on MiniGrid-FourRooms-v0, using selected DreamerV3 stabilization components rather than full official DreamerV3.
The case study covers FourRooms and zero-retune DoorKey-8x8 transfer. Four rounds reused FourRooms validation seeds 100..299. On sealed seeds 1000..1199, greedy success fell **70.0% → 66.0% (−4.0 pp)** and stochastic success fell **74.0% → 69.5% (−4.5 pp)**. Five of six checkpoint-policy scores fell. Greedy goal discovery declined from 73.3% to 69.5% while conversion given visibility held near 95%. [Replay counts and episode-level uncertainty](replays.md)

A world model learns a small simulator from experience. An agent can then imagine actions, predict their rewards, and choose what to do. That sounds straightforward until the simulator learns a beautiful room with no goal, or invents a reason to postpone winning forever.

This guide is for the moment when your loss curves look fine and your agent is useless. Follow the evidence from pixels to predicted rewards to decisions. Each failure below gives you a test to try before making the network bigger. The [lab notebook](../results.md) keeps the exhaustive tables; here we keep the lessons.

## Failure Mode 1: Low Pixel Loss, Completely Blind to the Goal

**Symptom.** The reconstructed walls looked better and global pixel error fell **18×**, but the decoder still erased the small green goal tile. The agent barely beat random actions. A good average reconstruction was hiding a catastrophic mistake in the part of the image that determined success.

Think of the loss as a vote by every pixel. Gray walls and dark floors vote constantly. The goal appears rarely and moves around the image, so any particular location is almost always something else: roughly a **600:1 spatial/color rarity trap**. Predicting background everywhere is a cheap way to win that vote. Increasing the weight on the entire image just makes the model try harder at the same unfair contest.

**Diagnostic Test You Can Run.** Split reconstruction error into object-of-interest MSE and background MSE. Inspect actual reconstructions where the important object is present. Then mask its visual cue *before encoding*, hold the action and other inputs fixed, and inspect predicted reward, value, and action changes. Follow this with persistent-mask rollouts: a small value change can reflect a blind critic, as the DoorKey example below shows. A low total loss cannot answer this question.

**Fix.** We weighted colorful pixels more strongly, oversampled sequences containing positive transitions, and trained the done predictor on true termination rather than time-limit truncation. These changes gave the rare cue a learning signal and kept timeouts from masquerading as goal events. Chroma weighting uses color contrast rather than a hard-coded green detector; the later DoorKey experiment transfers the combined recipe, without isolating this ingredient's effect.

**See It Live / Deep Link.** [Open seed 108 at step 29 with goal erasure enabled](https://alpatrykos.github.io/minidreamer/?ep=108&step=29&erase=1). Toggle **Erase Green Goal (`G := R`)** and watch `V_task` drop from **0.94 to 0.50**, while the peak imagined reward falls to approximately zero. Value means expected future reward, so this is evidence that the visual cue matters to the decision.

The single-step inspector probe forks only the current observation from the preceding recurrent state. Earlier memory of the goal can persist; it neither rewrites the real episode nor erases the entire observation history. The offline masking diagnostic can erase the full prefix. These probes test dependence on a cue, not universal proof that the model understands goals.

## When the Microscope's Own Value Meter Misleads

On DoorKey, a tiny single-step value change initially encouraged the wrong explanation. Persistent green masking produced **0/200 wins on both 6×6 and 8×8**, even though the agents opened the door **200/200** times. The policy needs those goal pixels. The earlier position-based explanation was falsified.

Hide yellow before pickup and success falls to **7/200 on 6×6 and 0/200 on 8×8**. After the key is seen on two consecutive unmasked steps, `memory_hold` activates `mask="yellow"`, masking all yellow pixels (key and yellow door) through the end of the episode: pickup succeeds in just **19/104 eligible 6×6 episodes and 0/175 eligible 8×8 episodes**. Move the visible key instead, and pickup follows it to its new cell in **104/104 and 175/175** eligible episodes, with **200/200 wins** in each full cohort. These are behavioural tests of memory and current vision; a one-frame fork cannot substitute for them.

Why does the value meter barely react? Remove the key entirely and `V_task` stays near **0.83 / 0.78** for 60 steps (**0.833 / 0.777** mean on 6×6 / 8×8). The critic has never seen an unsolvable episode and treats the missing key like more searching. Even removal at the first observation gives a small delta, so remembered sightings cannot explain it.

**Diagnostic Test You Can Run.** Compare action distributions, then hold the mask through subsequent observations and measure actual outcomes. Key-only masking flips the greedy action on **40.4% / 62.2%** of eligible frames; true key deletion gives similar changes. Keep a placebo: a same-area patch on non-object pixels leaves **198/200** wins on 6×6 but only **125/200** on 8×8. That substantial drop limits claims that every lost win is specific to the object's colour. Placebos match area, not luminance or shape.

**See It Live.** In the [six-episode Dream Inspector](https://alpatrykos.github.io/minidreamer/), choose a DoorKey episode and **“Hold mask for whole episode”**. Watch actions and the masked trajectory alongside the value readout. The hosted trajectories run for 80 steps; the [N=200 behavioural suite](../results/doorkey_counterfactual_n200.json) uses 200-action interventions and a separate native-limit baseline, not a full native-limit intervention test.

## Failure Mode 2: The Procrastinating Planner

**Symptom.** The model passed every offline check we had, including choosing the winning action in a one-step near-goal test. In the actual planner, the agent stood dancing in front of the goal: about **79% no-ops**. Looking farther ahead made it worse.

We had combined positive-transition oversampling with `reward_pos_weight=10`. That extra loss weight biased uncertain non-goal predictions slightly positive, about **+0.013 per step**. An eight-step planner could collect imaginary reward by waiting, then finish at the end of its imagined future. On the next real step it replanned and pushed winning back again. “Later” was always more profitable than “now.”

**Diagnostic Test You Can Run.** Plot predicted rewards on frames whose true reward is zero, separately from rewarding frames. Examine action sequences, not just their total predicted return. Temporarily shorten the effective planning horizon by lowering `discount`: if goal entry suddenly works, investigate whether waiting earns invented reward. This is a calibration probe, not proof that short horizons are always better.

**Fix.** Remove redundant loss weighting on top of positive oversampling: `reward_pos_weight: 10 → 1`. Keep enough successful transitions in the training data while letting the reward head learn an unbiased target. Then rerun the closed-loop planner: a one-step oracle can pass while repeated replanning still fails.

**See It Live / Deep Link.** [Inspect the later agent’s near-goal reward forecast](https://alpatrykos.github.io/minidreamer/?ep=108&step=29&h=8). Scrub the dream horizon and compare waiting with the predicted goal event. This replay contains the final Exp 5B-2 agent, not the historical procrastinating planner; the original failure and discount intervention are recorded in [the lab notebook](../results.md).

## Failure Mode 3: Curiosity Wireheading

**Symptom.** Adding exploration produced **0.0% wins while visiting more rooms**. The agent could find the goal and still avoid finishing. Its critic predicted **V ≈ 1.9–2.2**, even though the task’s maximum extrinsic return was **R_max = 1.0**.

We had added scale-invariant, z-scored Plan2Explore curiosity bonuses directly to the environmental reward. Novelty could keep paying after the task reward had become available. Entering the terminal goal forfeited those future bonuses, so dodging it made sense under the objective we supplied. The agent was optimizing the wrong bargain.

**Diagnostic Test You Can Run.** Compare critic values with the environment’s maximum possible extrinsic return. Values above that bound reveal a mismatch if the critic is supposed to estimate task return; for a mixed-reward critic, they expose how large the extra objective has become. Also track **success given goal visible** separately from **goal visible**. Finding more goals and converting fewer of them are different problems, hidden by a single success rate.

**Fix.** Decouple the objectives. A pure-extrinsic **task** actor-critic learns to finish; a quarantined **explorer** actor-critic learns curiosity. Use the explorer only for collection handoffs that do not consult privileged goal information. Task values returned below the task ceiling. This separates who gathers experience from what “good” means to the task policy.

**See It Live / Deep Link.** [Compare task and explorer values in the final agent](https://alpatrykos.github.io/minidreamer/?ep=108&step=29). The inspector labels them separately because they estimate different rewards. This is the decoupled successor, not a replay of the zero-win wireheaded checkpoint; [the lab notebook](../results.md) preserves that negative result.

## Negative Result Worth Keeping: Why Single-Seed Test-Time Tricks Fooled Us

**Symptom.** Switching from explorer to task actor when `V_task` crossed a threshold looked excellent on training seed 0: **+14.5 percentage points**. Across three training seeds, the self-normalized gates instead regressed best-checkpoint success by roughly **6–13 points**. Brief value dips during an approach handed control back to the explorer just before the agent could finish.

**Diagnostic Test You Can Run.** Log every policy handoff alongside observations and values. Look for mid-approach flip-backs, then evaluate the same rule across independently trained seeds. A threshold that works with one critic’s calibration may fail with another. Separate evaluation episode diversity from training-seed diversity; you need both.

**Fix.** We rejected the test-time gates. There is no demonstrated general fix here. Better episode-specific search is the next question: lifelong curiosity can saturate as an ensemble learns familiar dynamics, and about **87% of remaining failures never see the goal**. Improving the final approach cannot rescue a goal that never enters view.

**See It Live / Deep Link.** [Watch an actual goal-never-visible miss on seed 106, step 48](https://alpatrykos.github.io/minidreamer/?ep=106&step=48). Play or scrub the rest of the episode. This is a final-agent search failure, not a recording of the rejected gating policy. Its missing goal is precisely why visibility and conversion deserve separate measurements.

## What We Changed Afterward (and What We Can't Isolate)

We moved from Gaussian latents to **32×32 discrete categorical latents**, increasing parameter count **2.53×**. There is no capacity-matched Gaussian control yet. We then added **RMSNorm+SiLU MLPs** and a **symlog two-hot 255-bin critic** together. These are useful implementation choices to examine, but the bundled experiment does not isolate which component helped.

Across **n = 3 training seeds**, no single adjacent step is separable from seed noise (Welch’s t, **p ≈ 0.18–0.50**). The cumulative change from Exp 4b (**47.2% greedy**) to Exp 5B-2 (**70.0% greedy / 74.0% stochastic**) clears **p ≈ 0.045** for greedy success. That supports the combined progression on this validation split; it does not establish a causal gain for each ingredient on either FourRooms or DoorKey. Every per-seed table remains in [results.md](../results.md), with [machine-readable summaries](../results/heldout_summary.json).

## Zero-Retune Transfer: A Larger DoorKey Family

With the FourRooms recipe frozen and only the forced bootstrap collection-policy substitution, fresh pre-registered DoorKey-8x8 training **seeds 3, 4, 5** reached **72.67% ± 30.99 pp greedy** (primary) and **87.33% ± 21.94 pp stochastic**. All three latest checkpoints reached 100k steps; each was evaluated on **N=200 seeds 100..299**. Both policies meet **Clear zero-retune transfer**: mean at least 50%, all three seeds above 30%. This is a Dreamer-style agent with selected DreamerV3 stabilization components, not full official DreamerV3.

The greedy SD is **31.0 percentage points**, with seed4 at **39% greedy / 62% stochastic**. First-reward timing remains an important source of variation; a uniform random policy won **3/200 (1.5%)** on validation seeds 100..299 at the native 640-step limit. The earlier Colab four-job pack is a separate wall-capped pilot: **endpoint incomplete; Clear vs Partial undetermined**. Its completed seed0 is never pooled into the new headline.

There are **20,400 full start states**, **300 key/door layouts**, **20 wall/door configurations**, and one fixed goal cell. Held-out seeds test start-state recombination within this small family. In pilot seed0, **177/200** starts were novel but about **89%** of key/door layouts had been seen. The supplementary 6×6 seed1 solved **200/200** without a late 90k stall on an evaluation with **178/200 repeated start states**. These overlap measurements belong to the pilot checkpoints, not the fresh pack. See [the complete transfer record](../results.md#13-move-3b-doorkey-8x8-zero-retune-transfer--n200-behavioural-counterfactuals).

## MiniDreamer vs. Full Official DreamerV3

The comparison is about mechanisms, not exact parity. The [official configuration](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/configs.yaml) and [actor-critic losses](https://github.com/danijar/dreamerv3/blob/main/dreamerv3/agent.py) are the reference; sizes and defaults vary by release and preset.

| Component | MiniDreamer (Exp 5B-2) | Relationship to official DreamerV3 |
|:---|:---|:---|
| Latents and KL | Discrete 32×32, unimix, balanced KL, free bits | Same mechanism, different details; official sizes and KL scales vary |
| MLPs | RMSNorm + SiLU | Same mechanism, different details; widths and depth differ |
| Value critic | Symlog two-hot, 255 bins; target-critic bootstrap and actor baseline | Same mechanism, different details; official defaults bootstrap online and regularize toward the slow critic |
| Return scaling | EMA of 5th–95th percentile spread | Same mechanism, different details in implementation |
| Actor and imagination | Unimix actor, imagined λ-returns; entropy coefficient 0.003 | Same mechanism, different details; official entropy default is 3e-4 |
| Reward head | Scalar MSE on binary targets | Simpler than official distributional reward prediction |
| Vision and recurrence | ReLU CNNs, sigmoid decoder, plain GRUCell | Simpler than official normalized networks and block recurrent core |
| Optimization | Adam, global gradient norm clipping | Different optimizer and clipping implementation |
| Task extras | Chroma weighting, positive oversampling, terminated-only done, dual actors | MiniDreamer-specific training choices |

The [actor-critic code](../src/minidreamer/models/actor_critic.py), [base config](../configs/dreamer/fourrooms_dreamer.yaml), and [Exp 5B-2 overrides](../configs/dreamer/fourrooms_dreamer_exp5b2_dreamerv3.yaml) are the source of truth for this implementation.

## Try the Dream Inspector

[Open the hosted demo](https://alpatrykos.github.io/minidreamer/) with no install. Compare observation, reconstruction, imagined reward, and value before changing a hyperparameter.

For your own local session, follow the [checkpoint download and installation steps](../README.md#quick-start), then run:

```bash
minidreamer-inspect --checkpoint dreamer_best.pt --seed 108
minidreamer-evaluate dreamer --checkpoint dreamer_best.pt --seed-start 100 --episodes 200 --mode both
```

The inspector supports a deterministic rollout alongside Sampled #1–#3 diverging dream branches, plus selectable colour counterfactual masks (`green`, `yellow`, `red`, `blue`, `all_chroma`). These samples illustrate possible futures rather than a calibrated outcome distribution. Use them to form a diagnosis, then test it across episodes and training seeds.
