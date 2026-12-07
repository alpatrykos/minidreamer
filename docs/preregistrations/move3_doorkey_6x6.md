# Move 3: DoorKey-6x6 zero-retune pre-registration

Research question: Does Exp 5B-2 transfer zero-retune to `MiniGrid-DoorKey-6x6-v0`?

Config: `configs/dreamer/doorkey_6x6_exp5b2_zero_retune.yaml`, inheriting
`fourrooms_dreamer_exp5b2_dreamerv3.yaml`. Apart from environment and project
identifiers, the sole deviation is `collection.bootstrap_fallback_policy: random`.
FourRooms' restricted three-action fallback cannot pick up keys or toggle doors.
Every model, loss, replay, exploration and actor-critic hyperparameter is unchanged.
The supplied 20k-step uniform random baseline floor is 4/58 = 6.9% wins,
with native `max_steps=360`; training and evaluation retain that native limit.

Stage 1 is offline CPU only, $0.00. This document must be committed before
any paid run; Stage 2 requires separate review and launch authorization.

## Hardware and hard budget

One RTX 4090 SECURE via cloudpack; three concurrent training seeds 0, 1, 2,
each with 100k environment steps. Launch options: `--threads-per-job 4`,
`--sync-policy essential`, `--max-run-usd 3.50`, `--max-wall-minutes 210`,
`--assume-balance-usd 20.42`. No cross-GPU fallback.

## Evaluation and interpretation

Use `minidreamer-evaluate dreamer` on unseen N=200 seeds 100..299 for each
training seed, reporting `success_rate` (CLI `win_rate`) on `dreamer_latest.pt`
for both greedy and stoch policies, per-seed outcomes and mean ± SD (ddof=1)
over n=3 training seeds. Greedy latest is the primary interpretation endpoint;
stoch latest is reported separately under the same bands, never selected post hoc.
Also evaluate `dreamer_best.pt`, goal_visible_rate, succ|gvis
(`success_given_goal_visible`), key_picked_rate, door_opened_rate and task_critic_V
(mean over decision states). Goal visibility remains the existing green pixel metric.

- Mean latest >=60% with 3/3 seeds >40%: **clear zero-retune transfer**.
- Mean latest 25%–59% (including fractional values below 60%), or mean >=60%
  with fewer than 3/3 seeds >40%: **partial transfer**; diagnose key vs door
  vs horizon-15 bottleneck.
- Mean latest <25%: **honest Failure Mode #4**; document the mechanism in
  the Field Guide and Dream Inspector. This band takes precedence over the
  fewer-than-three-seeds clause.
