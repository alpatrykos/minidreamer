"""CPU-only, deterministic interventions through the project's wrapped observation path.

Rates use episodes as denominator; single-step probes use eligible nonterminal frames.
Teleport and memory rates additionally report their intervention-eligible denominator.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import gymnasium as gym
import numpy as np
import torch

from minidreamer.envs.make_env import make_env_from_config
from .engine import _check_goal_pixels, mask_observation, encode_rgb_png_base64


class CachedPosterior:
    """Memoize deterministic encoder outputs, keeping RSSM updates exact."""
    def __init__(self, model):
        self.model, self.cache = model, {}

    def __call__(self, prior, action, obs):
        key = obs.tobytes()
        embed = self.cache.get(key)
        if embed is None:
            embed = self.model.encode(self.model._prepare_single_observation(obs))
            if len(self.cache) >= 512:
                self.cache.clear()
            self.cache[key] = embed
        act = None if action is None else torch.as_tensor(action, device=self.model.device).view(1)
        return self.model.rssm.observe(prior, act, embed, sample=False)[0]


def rerender(env):
    chain, current = [], env
    while current is not env.unwrapped:
        if isinstance(current, gym.ObservationWrapper):
            chain.append(current)
        current = current.env
    obs = current.gen_obs()
    for wrapper in reversed(chain):
        obs = wrapper.observation(obs)
    return np.asarray(obs, dtype=np.float32)


def positions(env, kind):
    g = env.unwrapped.grid
    return [(x, y) for x in range(g.width) for y in range(g.height)
            if g.get(x, y) is not None and g.get(x, y).type == kind]


def placebo_mask(obs, count, env=None):
    """Nearest-to-centre compact patch on achromatic wall/floor pixels.

    Reject object colours and the agent's bottom-centre tile. In DoorKey the
    remaining nonblack achromatic pixels are walls/floor. Black floor can be
    included; replace with .15 (or .3 if already .15), so every selected pixel
    changes. Count is exact or explicitly fails rather than silently shrinking.
    """
    safe = np.ptp(obs, axis=-1) < .02
    h, w = safe.shape
    if env is not None:
        # Symbolic view is x,y whereas rendered pixels are row,column. Erode
        # tile boundaries to exclude bilinear object-colour spill and black
        # interiors of keys/doors, not merely chromatic object pixels.
        grid = env.unwrapped.gen_obs()["image"][..., 0].T
        yy, xx = np.indices((h, w))
        gy, gx = yy*7//h, xx*7//w
        safe &= np.isin(grid[gy, gx], (1, 2, 3))
        safe &= (yy*7 % h >= 7) & (xx*7 % w >= 7)
        safe &= (yy*7 % h < h-7) & (xx*7 % w < w-7)
    safe[h*6//7:, w*3//7:(w*4+6)//7] = False
    ys, xs = np.nonzero(safe)
    if count > len(xs):
        raise ValueError("Insufficient non-object pixels for matched placebo")
    order = np.argsort((ys-h/2)**2 + (xs-w/2)**2, kind="stable")[:count]
    out = obs.copy()
    y, x = ys[order], xs[order]
    out[y, x] = np.where(np.abs(obs[y, x, :1]-.15) < .01, .3, .15)
    return out, int(count)


def teleport_key(env):
    u = env.unwrapped
    keys, doors = positions(env, "key"), positions(env, "door")
    if not keys or not doors:
        return None
    old = keys[0]
    candidates = [(x, y) for x in range(1, doors[0][0]) for y in range(1, u.height-1)
                  if u.grid.get(x, y) is None and (x, y) != tuple(u.agent_pos)
                  and abs(x-old[0])+abs(y-old[1]) >= 2]
    if not candidates:
        return None
    new = candidates[0]
    key = u.grid.get(*old)
    u.grid.set(*old, None)
    u.grid.set(*new, key)
    key.cur_pos = np.array(new)
    return old, new


@torch.inference_mode()
def rollout(engine, seed, mode="normal", max_steps=200, *, frames=False,
            probes=None, placebo_pixels=0, sighting_steps=2, diagnostics=False):
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    config = {**engine.config, "env": {**engine.config["env"], "id": engine.env_id}}
    env = make_env_from_config(config, seed=seed)
    u, wm, ac = env.unwrapped, engine.world_model, engine.task_actor_critic
    try:
        obs, _ = env.reset(seed=seed)
        if mode == "keyless":
            for pos in positions(env, "key"):
                u.grid.set(*pos, None)
            obs = rerender(env)
        posterior = CachedPosterior(wm)
        prev, action, consecutive, activated = None, None, 0, False
        picked = opened = solved = visited_old = False
        teleported = None
        rows, values, counts = [], [], []
        rewards = []
        saw_goal = False
        for t in range(max_steps+1):
            symbolic = u.gen_obs()["image"][..., 0]
            key_visible, goal_visible = bool((symbolic == 5).any()), bool((symbolic == 8).any())
            carrying = u.carrying is not None
            picked |= carrying
            opened |= any(u.grid.get(*p).is_open for p in positions(env, "door"))
            # Activate only after k previous unmasked posterior updates have
            # actually seen the key, rather than masking the kth sighting.
            if mode in ("memory_hold", "teleport") and not activated and not carrying and consecutive >= sighting_steps:
                if mode == "teleport":
                    teleported = teleport_key(env)
                    activated = teleported is not None
                    obs = rerender(env)
                else:
                    activated = True
            consecutive = consecutive+1 if key_visible and not carrying else 0
            if teleported:
                visited_old |= tuple(u.agent_pos) == teleported[0]
            target = mode.removeprefix("mask:") if mode.startswith("mask:") else "none"
            if (mode == "persistent_yellow_pre_pickup" and not picked
                or mode == "persistent_yellow_post_pickup" and picked
                or mode == "memory_hold" and activated):
                target = "yellow"
            if mode == "persistent_green_whole_episode":
                target = "green"
            # For the graded battery, match the placebo area to the current
            # observation on its own trajectory before each recurrent update.
            if mode.startswith("placebo:"):
                target = mode.removeprefix("placebo:")
            pixels = obs if config["env"].get("normalize_obs", True) else obs.astype(np.float32) / 255
            if diagnostics and not saw_goal:
                saw_goal = _check_goal_pixels(pixels)["goal_visible"]
            fed, count = mask_observation(pixels, target)
            if mode.startswith("placebo:") and count:
                fed, count = placebo_mask(pixels, count, env)
            if not config["env"].get("normalize_obs", True):
                fed = np.rint(fed * 255).astype(obs.dtype)
            if mode == "persistent_placebo_whole_episode":
                fed, count = placebo_mask(obs, placebo_pixels, env)
            counts.append(count)
            prior = wm.initial_state(1) if prev is None else prev
            state = posterior(prior, action, fed)
            probs = ac.actor(state.features()).probs.squeeze(0).cpu().numpy()
            value = float(ac.critic(state.features()).item())
            values.append(value)
            chosen = int(probs.argmax())
            if frames:
                rows.append(dict(step=t, obs_png=encode_rgb_png_base64(fed, quantize_colors=16),
                    action=engine.action_names[chosen], action_probs=probs.tolist(), v_task=value,
                    key_picked=picked, door_opened=opened, goal_visible=goal_visible))
            if t == max_steps or solved or (t and done):
                break
            if probes is not None:
                targets = []
                if not carrying:
                    targets.append(("yellow_pre_pickup_all", "yellow"))
                    if key_visible and not bool((symbolic == 4).any()):
                        targets.append(("yellow_pre_pickup_key_only", "yellow"))
                else:
                    targets.append(("yellow_post_pickup", "yellow"))
                if goal_visible:
                    targets.append(("green_goal_visible", "green"))
                for label, colour in targets:
                    altered, n = mask_observation(obs, colour)
                    if not n:
                        continue
                    variants = [(label, altered), ("placebo_"+label, placebo_mask(obs, n, env)[0])]
                    if key_visible and not carrying and colour == "yellow":
                        pos = positions(env, "key")[0]
                        key = u.grid.get(*pos)
                        try:
                            u.grid.set(*pos, None)
                            variants.append(("key_removal_"+label, rerender(env)))
                        finally:
                            u.grid.set(*pos, key)
                    for name, image in variants:
                        fork = posterior(prior, action, image)
                        p = ac.actor(fork.features()).probs.squeeze(0).cpu().numpy()
                        probes[name].append(dict(dv=float(ac.critic(fork.features()).item())-value,
                            tv=float(abs(p-probs).sum()/2), before=engine.action_names[chosen],
                            after=engine.action_names[int(p.argmax())], pixels=n))
            obs, reward, terminated, truncated, _ = env.step(chosen)
            if diagnostics:
                rewards.append(float(reward))
            solved |= reward > 0
            done = terminated or truncated
            prev, action = state, chosen
        result = dict(seed=seed, mode=mode, steps=t, solved=solved, key_picked=picked,
                    door_opened=opened, activated=activated, visited_old=visited_old,
                    teleported=teleported, picked_new=bool(teleported and picked),
                    values=values, frames=rows, max_steps=max_steps,
                    mean_masked_pixels=float(np.mean(counts)))
        if diagnostics:
            result.update(rewards=rewards, saw_goal=saw_goal,
                          edited_decisions=sum(n > 0 for n in counts[:t]))
        return result
    finally:
        env.close()


def summarize(rows):
    return dict(n=len(rows), wins=sum(r["solved"] for r in rows),
        win_rate=float(np.mean([r["solved"] for r in rows])),
        key_picked_rate=float(np.mean([r["key_picked"] for r in rows])),
        door_opened_rate=float(np.mean([r["door_opened"] for r in rows])),
        mean_steps=float(np.mean([r["steps"] for r in rows])))


def _worker_rollouts(job):
    checkpoint, env_id, seeds, mode, cap, count = job
    from .engine import DreamInspectorEngine
    torch.set_num_threads(1)
    engine = DreamInspectorEngine(checkpoint, env_id=env_id, device="cpu")
    try:
        return [rollout(engine, s, mode, cap, placebo_pixels=count) for s in seeds]
    finally:
        engine.close()


def evaluate(engine, seeds, max_steps=200, workers=1):
    seeds = list(seeds)
    if not seeds:
        raise ValueError("At least one seed required")
    probes = defaultdict(list)
    normal = [rollout(engine, s, max_steps=engine.env.unwrapped.max_steps, probes=probes) for s in seeds]
    # Mean across actual colour-intervened baseline frames (yellow and green),
    # excluding duplicate key-only subgroup; rounded once for persistent placebo.
    pixels = [r["pixels"] for k, rs in probes.items() if k in
              ("yellow_pre_pickup_all", "yellow_post_pickup", "green_goal_visible") for r in rs]
    count = round(float(np.mean(pixels))) if pixels else 0
    result = {"normal_native": summarize(normal), "persistent_placebo_pixels": count}
    modes = ("normal", "persistent_yellow_pre_pickup", "persistent_yellow_post_pickup",
             "persistent_green_whole_episode", "persistent_placebo_whole_episode", "memory_hold", "teleport", "keyless")
    all_rows = defaultdict(list)
    if workers > 1:
        jobs = [(str(engine.checkpoint_path), engine.env_id, seeds[i:i+50], mode,
                 60 if mode == "keyless" else max_steps, count)
                for mode in modes for i in range(0, len(seeds), 50)]
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for job, rows in zip(jobs, pool.map(_worker_rollouts, jobs)):
                all_rows[job[3]].extend(rows)
    for mode in modes:
        rows = all_rows[mode] if workers > 1 else [rollout(engine, s, mode,
            60 if mode == "keyless" else max_steps, placebo_pixels=count) for s in seeds]
        summary = summarize(rows)
        if mode in ("memory_hold", "teleport"):
            eligible = [r for r in rows if r["activated"]]
            summary.update(eligible_n=len(eligible),
                memory_hold_key_pickup_rate=float(np.mean([r["key_picked"] for r in eligible])) if eligible else None,
                picked_new_count=sum(r["picked_new"] for r in eligible),
                visited_old_count=sum(r["visited_old"] for r in eligible))
        if mode == "keyless":
            summary["v_task_by_step"] = {str(t): float(np.mean([r["values"][t] for r in rows])) for t in (0,10,20,40,60)}
            summary["mean_v_task_60"] = float(np.mean([r["values"][:60] for r in rows]))
        result[mode] = summary
        print(engine.env_id, mode, summary, flush=True)
    result["single_step"] = {k: dict(n=len(rs), delta_v_mean=float(np.mean([r["dv"] for r in rs])),
        delta_v_median=float(np.median([r["dv"] for r in rs])), tv_mean=float(np.mean([r["tv"] for r in rs])),
        action_flip_rate=float(np.mean([r["before"] != r["after"] for r in rs])),
        transitions=dict(Counter(r["before"]+" -> "+r["after"] for r in rs if r["before"] != r["after"])))
        for k, rs in probes.items()}
    return result
