"""Lesion-and-restore training experiment on Gymnasium Ant-v5 (v3: SAC).

Groups (same total pretraining steps):
  A  full body the whole time                                (control)
  B  full -> disable each leg in turn -> full body again     (lesion-and-restore)
  C  random leg disabled in 40% of episodes the whole time   (random-lesion control)
  D  full -> random leg every episode -> full body again      (same phases as B, random lesion)
  S  no pretraining, learns the new task from scratch          (baseline)
  T  full -> find the leg it relies on most, disable it long,
        brief turns for the other legs -> full body again      (targeted lesion)

After pretraining on walking forward, each model is
  1) tested for robustness: forward return with each leg disabled
  2) fine-tuned on a NEW task (walking backward); the learning curve is saved

v3: switched from PPO to SAC, the standard algorithm for Ant. PPO runs either
stood still (v1) or learned to lunge forward and fall over (v2).

Quick check that the robot learns to walk (~30-40 min):
  python lesion.py --group A --seed 0 --steps 300000 --ft-steps 20000 --out check
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

# Ant-v5 action indices for each leg (hip, ankle)
LEGS = [(2, 3), (4, 5), (6, 7), (0, 1)]  # front-left, front-right, back-left, back-right
LEG_NAMES = ["front_left", "front_right", "back_left", "back_right"]

# (which leg is disabled, fraction of total pretraining steps)
# "random": each episode, with probability RANDOM_MODES[...], one random leg is disabled
SCHEDULES = {
    "A": [(None, 1.0)],
    "B": [(None, 0.4), (0, 0.1), (1, 0.1), (2, 0.1), (3, 0.1), (None, 0.2)],
    "C": [("random", 1.0)],
    # D: same three phases as B, but the middle 40% disables a random leg every episode
    "D": [(None, 0.4), ("random_all", 0.4), (None, 0.2)],
    # S: no pretraining; learns the new task from scratch (baseline)
    "S": [],
    # T: targeted. Full body 40%, then measure which leg the robot relies on most and disable
    # it for 30%, then the other three legs ~3.3% each, then full body 20%. Built in main().
    "T": [(None, 0.4)],
}
T_TARGET_FRAC = 0.3      # steps with the relied-on leg disabled
T_OTHERS_FRAC = 0.1 / 3  # each of the other three legs
T_RESTORE_FRAC = 0.2
RANDOM_MODES = {"random": 0.4, "random_all": 1.0}

SAC_KW = dict(learning_starts=10_000, batch_size=256, learning_rate=3e-4,
              buffer_size=1_000_000, gamma=0.99, tau=0.005)


class LegLesion(gym.ActionWrapper):
    """Zeroes the torques of one leg, so that leg goes limp."""

    def __init__(self, env, leg=None, random_p=0.0):
        super().__init__(env)
        self.set_lesion(leg, random_p)

    def set_lesion(self, leg=None, random_p=0.0):
        self.leg = leg
        self.random_p = random_p
        self.active = leg
        if not hasattr(self, "counts"):
            self.counts = [0] * (len(LEGS) + 1)  # steps per disabled leg; last = none

    def get_counts(self):
        return list(self.counts)

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        if self.random_p > 0:
            if self.np_random.random() < self.random_p:
                self.active = int(self.np_random.integers(len(LEGS)))
            else:
                self.active = None
        return out

    def action(self, action):
        self.counts[len(LEGS) if self.active is None else self.active] += 1
        if self.active is None:
            return action
        action = np.array(action, copy=True)
        action[list(LEGS[self.active])] = 0.0
        return action


class Backward(gym.Wrapper):
    """New task: reward walking backward instead of forward."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = reward - 2.0 * info["reward_forward"]
        return obs, reward, terminated, truncated, info


def make_env(seed, leg=None, random_p=0.0, task="forward", monitor_dir=None):
    def build():
        env = gym.make("Ant-v5")
        if task == "backward":
            env = Backward(env)
        return LegLesion(env, leg=leg, random_p=random_p)

    # Monitor sits outermost, so logged returns use the raw task reward
    return make_vec_env(build, n_envs=1, seed=seed, monitor_dir=monitor_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=SCHEDULES, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000, help="pretraining steps")
    p.add_argument("--ft-steps", type=int, default=300_000, help="fine-tuning steps on new task")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    torch.set_num_threads(1)  # lets several runs share a laptop CPU
    out = Path(args.out) / f"{args.group}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"[{args.group} seed {args.seed}]"

    ft_env = make_env(args.seed + 100, task="backward")
    eval_env = make_env(args.seed + 200, task="backward")

    if args.group == "S":
        # Baseline: no pretraining, learn the new task from scratch
        model = SAC("MlpPolicy", ft_env, seed=args.seed + 100, device="cpu", verbose=0, **SAC_KW)
    else:
        # 1. Pretrain on walking forward with this group's schedule
        env = make_env(args.seed, monitor_dir=str(out / "train_monitor"))
        model = SAC("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **SAC_KW)

        def run_phases(schedule):
            for leg, frac in schedule:
                if leg in RANDOM_MODES:
                    env.env_method("set_lesion", None, RANDOM_MODES[leg])
                    label = f"random leg (p={RANDOM_MODES[leg]})"
                else:
                    env.env_method("set_lesion", leg, 0.0)
                    label = "full body" if leg is None else f"no {LEG_NAMES[leg]}"
                model.set_env(env)  # forces a reset so the new body takes effect cleanly
                print(f"{tag} pretrain: {label}, {int(args.steps * frac):,} steps")
                model.learn(int(args.steps * frac), reset_num_timesteps=False, progress_bar=True)

        run_phases(SCHEDULES[args.group])

        if args.group == "T":
            # Which leg does the robot rely on? Disable each in turn and see which hurts most.
            scores = {}
            for i, name in enumerate(LEG_NAMES):
                m, _ = evaluate_policy(model, make_env(args.seed + 500, leg=i),
                                       n_eval_episodes=5, deterministic=True)
                scores[name] = float(m)
            full_m, _ = evaluate_policy(model, make_env(args.seed + 500),
                                        n_eval_episodes=5, deterministic=True)
            target = int(np.argmin([scores[n] for n in LEG_NAMES]))
            (out / "leg_importance.json").write_text(json.dumps(
                {"full_body": float(full_m), "with_leg_disabled": scores,
                 "relied_on_leg": LEG_NAMES[target]}, indent=2))
            print(f"{tag} full body {full_m:.0f}; with each leg disabled: "
                  + ", ".join(f"{n} {s:.0f}" for n, s in scores.items())
                  + f" -> relies most on {LEG_NAMES[target]}")
            others = [i for i in range(len(LEGS)) if i != target]
            run_phases([(target, T_TARGET_FRAC)] + [(i, T_OTHERS_FRAC) for i in others]
                       + [(None, T_RESTORE_FRAC)])
        model.save(out / "pretrained")

        # How many pretraining steps were actually spent with each leg disabled
        counts = env.env_method("get_counts")[0]
        steps_info = {f"no_{n}": c for n, c in zip(LEG_NAMES, counts[:4])}
        steps_info["full_body"] = counts[4]
        steps_info["lesioned_fraction"] = sum(counts[:4]) / max(sum(counts), 1)
        (out / "lesion_steps.json").write_text(json.dumps(steps_info, indent=2))
        print(f"{tag} lesioned fraction of pretraining: {steps_info['lesioned_fraction']:.1%}")

        # 2. Robustness: forward return with each leg disabled
        robust = {}
        for leg in [None, 0, 1, 2, 3]:
            name = "full_body" if leg is None else f"no_{LEG_NAMES[leg]}"
            mean, std = evaluate_policy(model, make_env(args.seed + 1000, leg=leg),
                                        n_eval_episodes=10, deterministic=True)
            robust[name] = {"mean": float(mean), "std": float(std)}
        # Zero-shot: how well it walks backward before any fine-tuning
        mean, std = evaluate_policy(model, make_env(args.seed + 300, task="backward"),
                                    n_eval_episodes=10, deterministic=True)
        robust["zero_shot_backward"] = {"mean": float(mean), "std": float(std)}
        (out / "robustness.json").write_text(json.dumps(robust, indent=2))
        full = robust["full_body"]["mean"]
        print(f"{tag} full-body forward score: {full:.0f}")
        if full < 1500:
            print(f"{tag} WARNING: score below 1500; the robot may not be walking well.")

        # 3. Fine-tune on a new task: keep networks and optimizer, fresh replay buffer
        model = SAC.load(out / "pretrained", env=ft_env, device="cpu")
        model.set_random_seed(args.seed + 100)
    callback = EvalCallback(eval_env, eval_freq=max(args.ft_steps // 20, 1),
                            n_eval_episodes=5, deterministic=True,
                            log_path=str(out / "finetune"), verbose=0)
    print(f"{tag} fine-tune on walking backward: {args.ft_steps:,} steps")
    model.learn(args.ft_steps, reset_num_timesteps=True, callback=callback, progress_bar=True)
    print(f"{tag} done -> {out}")


if __name__ == "__main__":
    main()
