"""
PPO training script for QuadcopterWaypointEnv (stable-baselines3).

Usage:
    python train.py                              # default run
    python train.py --timesteps 5e6 --n-envs 16  # longer, more parallel
    tensorboard --logdir runs/                   # monitor training

Outputs (under runs/<run_name>/):
    tb/                    TensorBoard event files
    checkpoints/           periodic model + VecNormalize snapshots
    best_model/            best model according to the eval callback
    eval/                  evaluations.npz (raw eval results)
    final_model.zip, vecnormalize.pkl
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from env import QuadcopterWaypointEnv, TaskConfig


class RewardComponentLogger(BaseCallback):
    """
    Logs the mean of each reward term (from info["reward_components"]) to
    TensorBoard under `reward_terms/<name>`, plus crash-reason counts.

    Why bother? The total episode reward alone hides *why* learning stalls.
    If `reward_terms/crash` dominates, the agent hasn't learned to hover yet;
    if `smooth` or `ang_rate` dominate, your penalty weights are too high and
    are drowning out the navigation signal. This is the single most useful
    plot for reward-shaping work.
    """

    def __init__(self, log_every: int = 1000):
        super().__init__()
        self.log_every = log_every
        self._sums: dict[str, float] = {}
        self._count = 0
        self._crashes: dict[str, int] = {}

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            for k, v in info.get("reward_components", {}).items():
                self._sums[k] = self._sums.get(k, 0.0) + v
            self._count += 1
            reason = info.get("crash_reason")
            if reason:
                self._crashes[reason] = self._crashes.get(reason, 0) + 1

        if self.n_calls % self.log_every == 0 and self._count > 0:
            for k, v in self._sums.items():
                self.logger.record(f"reward_terms/{k}", v / self._count)
            for k, v in self._crashes.items():
                self.logger.record(f"crashes/{k}", v)
            self._sums, self._count, self._crashes = {}, 0, {}
        return True


class SaveVecNormalizeOnBest(BaseCallback):
    """
    Called by EvalCallback each time a new best model is saved. Writes the
    *current* VecNormalize statistics next to best_model.zip.

    Why: the policy network only makes sense together with the obs
    normalization it was trained with. If we only saved the stats at the
    end of training, best_model.zip would be paired with stats from a later
    point in training (they keep drifting), or with none at all if the run
    is killed.
    """

    def __init__(self, save_path: Path):
        super().__init__()
        self.save_path = save_path

    def _on_step(self) -> bool:
        vec_norm = self.model.get_vec_normalize_env()
        if vec_norm is not None:
            vec_norm.save(str(self.save_path))
        return True


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timesteps", type=float, default=2e6)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--subproc", action="store_true", help="use SubprocVecEnv (true parallelism)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--logdir", type=str, default="runs")
    ap.add_argument("--eval-freq", type=int, default=25_000, help="in total env steps")
    ap.add_argument("--ckpt-freq", type=int, default=100_000, help="in total env steps")
    ap.add_argument("--n-eval-episodes", type=int, default=10)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument(
        "--torch-threads", type=int, default=1,
        help="CPU threads for PyTorch. Small MLPs are fastest with 1; the default "
        "(all cores) badly oversubscribes the CPU when running several trainings",
    )
    ap.add_argument(
        "--w-precision", type=float, default=TaskConfig.w_precision,
        help="weight of the sharp (10 cm) proximity kernel; 0 disables it",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    run_name = args.run_name or f"ppo_quad_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(args.logdir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Environments
    # ------------------------------------------------------------------ #
    vec_cls = SubprocVecEnv if args.subproc else DummyVecEnv
    # Task (reward) config shared by the train and eval envs.
    env_kwargs = dict(task=TaskConfig(w_precision=args.w_precision))
    # make_vec_env wraps each env in a Monitor, which records episode
    # return/length -> shows up in TensorBoard as rollout/ep_rew_mean.
    train_env = make_vec_env(
        QuadcopterWaypointEnv, n_envs=args.n_envs, seed=args.seed, vec_env_cls=vec_cls,
        env_kwargs=env_kwargs,
    )
    # VecNormalize keeps running mean/std of observations (and returns) and
    # standardizes them. Our raw obs mix meters, m/s, unit quaternions and
    # rad/s -- very different scales -- and neural nets train much better on
    # ~N(0,1) inputs. Reward normalization stabilizes the value-function
    # targets. NOTE: the normalization statistics are part of the policy!
    # You must save them and load them alongside the model for inference.
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    # Separate eval env: same normalization *wrapper* but frozen stats
    # (training=False) and raw rewards (so eval numbers are interpretable).
    # EvalCallback copies the training stats into it before every eval.
    eval_env = make_vec_env(
        QuadcopterWaypointEnv, n_envs=1, seed=args.seed + 10_000, env_kwargs=env_kwargs
    )
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    # ------------------------------------------------------------------ #
    # Model
    # ------------------------------------------------------------------ #
    # Hyperparameters are a reasonable starting point for continuous control
    # (close to the SB3 / rl-zoo defaults for MuJoCo-like tasks). Things
    # worth tuning first: n_steps*n_envs (rollout size), learning_rate,
    # ent_coef / log_std_init (exploration), and network size.
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=1024,          # per env -> rollout = n_steps * n_envs transitions
        batch_size=256,
        n_epochs=10,
        gamma=0.99,            # horizon ~ 1/(1-gamma) = 100 steps ~ 2 s at 48 Hz
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=dict(pi=[128, 128], vf=[128, 128]),
            activation_fn=torch.nn.Tanh,
            # Start with smallish exploration noise: std = exp(-1) ~ 0.37 in
            # action units. The default (std=1) makes the motors thrash
            # randomly and the drone flips before it can learn anything.
            log_std_init=-1.0,
        ),
        tensorboard_log=str(run_dir / "tb"),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #
    # Callback frequencies are counted in *calls*, and each call advances
    # all n_envs at once -- so divide by n_envs to get "every N env steps".
    per_call = lambda n: max(n // args.n_envs, 1)  # noqa: E731

    checkpoint_cb = CheckpointCallback(
        save_freq=per_call(args.ckpt_freq),
        save_path=str(run_dir / "checkpoints"),
        name_prefix="ppo_quad",
        save_vecnormalize=True,  # save obs stats next to every checkpoint
    )
    eval_cb = EvalCallback(
        eval_env,
        n_eval_episodes=args.n_eval_episodes,
        eval_freq=per_call(args.eval_freq),
        best_model_save_path=str(run_dir / "best_model"),
        log_path=str(run_dir / "eval"),
        deterministic=True,  # evaluate the mean action, no exploration noise
        callback_on_new_best=SaveVecNormalizeOnBest(run_dir / "best_model" / "vecnormalize.pkl"),
    )
    callbacks = CallbackList([checkpoint_cb, eval_cb, RewardComponentLogger()])

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    try:
        model.learn(total_timesteps=int(args.timesteps), callback=callbacks, tb_log_name="ppo")
    finally:
        # Save even on Ctrl+C so you don't lose a long run.
        model.save(run_dir / "final_model")
        train_env.save(str(run_dir / "vecnormalize.pkl"))
        print(f"Saved model and normalization stats to {run_dir}")
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()
