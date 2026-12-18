"""v0.2: fine-tune EXISTING pretrained models on a second new task, walking sideways.

No new pretraining. Loads results/<GROUP>_seed<N>/pretrained.zip (made by the v0.1
training script) and fine-tunes it with the full body, exactly as in v0.1, except
for the task:

    v0.1 new task: walk backward   reward = default - 2 * forward velocity
    v0.2 new task: walk sideways   reward = default - forward velocity + y velocity
                   (i.e. the forward-velocity term is replaced by velocity along +y,
                    90 degrees to the pretraining direction)

Everything else matches v0.1: SAC, fresh replay buffer, networks and optimizer
loaded from pretraining, 300k steps, evaluation every 15k steps with 5
deterministic episodes, same seed offsets (+100 fine-tune env, +200 eval env).
Group S starts from scratch with seed + 100, as in v0.1.

Usage:
    python finetune_sideways.py --group B --seed 0
    python finetune_sideways.py --group A --seed 0 --ft-steps 2000 --out smoke   # quick test
Output: results_sideways/<GROUP>_seed<N>/finetune/evaluations.npz
"""
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

SAC_KW = dict(learning_starts=10_000, batch_size=256, learning_rate=3e-4,
              buffer_size=1_000_000, gamma=0.99, tau=0.005)


class Sideways(gym.Wrapper):
    """New task: reward moving along +y instead of +x."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = reward - info["reward_forward"] + info["y_velocity"]
        return obs, reward, terminated, truncated, info


def make_env(seed):
    return make_vec_env(lambda: Sideways(gym.make("Ant-v5")), n_envs=1, seed=seed)


def check_reward_terms():
    """Fail fast if this Gymnasium version names the reward terms differently."""
    env = gym.make("Ant-v5")
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_space.sample())
    for key in ("reward_forward", "y_velocity", "x_velocity"):
        assert key in info, f"Ant-v5 info has no '{key}'; keys: {sorted(info)}"
    assert np.isclose(info["reward_forward"], info["x_velocity"]), \
        "forward_reward_weight is not 1; the sideways reward would be mis-scaled"
    env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True, help="A, B, C, D, T (pretrained) or S (from scratch)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ft-steps", type=int, default=300_000)
    p.add_argument("--models", default="results", help="folder holding <GROUP>_seed<N>/pretrained.zip")
    p.add_argument("--out", default="results_sideways")
    args = p.parse_args()

    torch.set_num_threads(1)
    check_reward_terms()
    out = Path(args.out) / f"{args.group}_seed{args.seed}"
    if (out / "finetune" / "evaluations.npz").exists() and args.ft_steps == 300_000:
        raise SystemExit(f"{out} already has results; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"[sideways {args.group} seed {args.seed}]"

    ft_env = make_env(args.seed + 100)
    eval_env = make_env(args.seed + 200)

    if args.group == "S":
        model = SAC("MlpPolicy", ft_env, seed=args.seed + 100, device="cpu", verbose=0, **SAC_KW)
    else:
        path = Path(args.models) / f"{args.group}_seed{args.seed}" / "pretrained.zip"
        if not path.exists():
            raise SystemExit(f"{tag} missing {path}")
        model = SAC.load(path, env=ft_env, device="cpu")
        model.set_random_seed(args.seed + 100)

    callback = EvalCallback(eval_env, eval_freq=max(args.ft_steps // 20, 1),
                            n_eval_episodes=5, deterministic=True,
                            log_path=str(out / "finetune"), verbose=0)
    print(f"{tag} fine-tune on walking sideways (+y): {args.ft_steps:,} steps", flush=True)
    model.learn(args.ft_steps, reset_num_timesteps=True, callback=callback, progress_bar=True)
    print(f"{tag} done -> {out}", flush=True)


if __name__ == "__main__":
    main()
