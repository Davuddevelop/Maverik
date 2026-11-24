"""
Precision benchmark: how close does a controller get to, and stay at, a target?

Both the PID baseline and a trained PPO policy are run on the same "station
keeping" task: one waypoint, an impossibly small `waypoint_radius` (so the
episode never ends early by "reaching" it), and a fixed duration. We then
look at the position error over the LAST few seconds, after transients die.

Metrics (per episode, then aggregated):
    final_err_cm   mean distance to target over the last `settle_window` s
    rms_err_cm     RMS distance over the same window (penalizes jitter)
    min_err_cm     closest approach during the whole episode
    crashed        whether the episode terminated early

Usage:
    python evaluate.py --pid
    python evaluate.py --run runs/<run_name>            # uses best_model/
    python evaluate.py --run runs/<run_name> --model final_model.zip
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from env import QuadcopterWaypointEnv, TaskConfig
from pid_controller import CascadedPIDController


def station_keeping_task(seconds: float) -> TaskConfig:
    return TaskConfig(episode_seconds=seconds, n_waypoints=1, waypoint_radius=1e-6)


def summarize(dist_trace: np.ndarray, ctrl_freq: int, settle_window: float, crashed: bool) -> dict:
    tail = dist_trace[-int(settle_window * ctrl_freq):]
    return {
        "final_err_cm": 100 * float(tail.mean()),
        "rms_err_cm": 100 * float(np.sqrt(np.mean(tail**2))),
        "min_err_cm": 100 * float(dist_trace.min()),
        "crashed": crashed,
    }


def eval_pid(n_episodes: int, seconds: float, settle_window: float, seed: int) -> list[dict]:
    env = QuadcopterWaypointEnv(task=station_keeping_task(seconds))
    results = []
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        ctrl = CascadedPIDController(env.params, dt=env.ctrl_dt)
        dists, crashed, done = [], False, False
        while not done:
            thrusts = ctrl.compute(env.get_state(), env.current_waypoint)
            _, _, term, trunc, info = env.step(env.thrusts_to_action(thrusts))
            dists.append(info["distance_to_waypoint"])
            crashed, done = bool(info["crash_reason"]), term or trunc
        results.append(summarize(np.array(dists), env.ctrl_freq, settle_window, crashed))
    env.close()
    return results


def eval_policy(run_dir: Path, model_file: str, n_episodes: int, seconds: float,
                settle_window: float, seed: int) -> list[dict]:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    task = station_keeping_task(seconds)
    venv = DummyVecEnv([lambda: QuadcopterWaypointEnv(task=task)])
    # The policy was trained on normalized observations -> we MUST apply the
    # exact same normalization stats, frozen. Forgetting this is the #1
    # reason "my trained policy flies terribly at test time".
    # Prefer stats saved next to the model (best_model/vecnormalize.pkl),
    # fall back to the run-level stats saved at the end of training.
    model_path = run_dir / model_file
    stats = model_path.parent / "vecnormalize.pkl"
    if not stats.exists():
        stats = run_dir / "vecnormalize.pkl"
    venv = VecNormalize.load(str(stats), venv)
    venv.training, venv.norm_reward = False, False
    model = PPO.load(str(model_path), device="cpu")

    results = []
    venv.seed(seed)
    for _ in range(n_episodes):
        obs = venv.reset()
        dists, crashed = [], False
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, infos = venv.step(action)
            # NB: on `done`, VecEnv auto-resets, so `infos` describes the
            # terminal step but `obs` is already the next episode's first obs.
            dists.append(infos[0]["distance_to_waypoint"])
            if done[0]:
                crashed = bool(infos[0]["crash_reason"])
                break
        results.append(summarize(np.array(dists), venv.envs[0].unwrapped.ctrl_freq,
                                 settle_window, crashed))
    venv.close()
    return results


def report(name: str, results: list[dict]) -> None:
    ok = [r for r in results if not r["crashed"]]
    print(f"\n== {name}: {len(results)} episodes, {len(results) - len(ok)} crashed ==")
    if not ok:
        return
    for key in ("final_err_cm", "rms_err_cm", "min_err_cm"):
        v = np.array([r[key] for r in ok])
        print(f"  {key:13s} median {np.median(v):7.2f}   p90 {np.percentile(v, 90):7.2f}   max {v.max():7.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pid", action="store_true", help="evaluate the PID baseline")
    ap.add_argument("--run", type=Path, help="training run directory to evaluate")
    ap.add_argument("--model", default="best_model/best_model.zip")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--settle-window", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    if not (args.pid or args.run):
        ap.error("pass --pid and/or --run")

    if args.pid:
        report("PID", eval_pid(args.episodes, args.seconds, args.settle_window, args.seed))
    if args.run:
        report(f"PPO {args.run.name}", eval_policy(
            args.run, args.model, args.episodes, args.seconds, args.settle_window, args.seed))


if __name__ == "__main__":
    main()
