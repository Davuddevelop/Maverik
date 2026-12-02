"""
Tests for the quadcopter environment and PID baseline.

Run:  pytest -v test_env.py
"""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env import QuadcopterEnv, QuadcopterWaypointEnv, QuadParams, mixer_matrix
from pid_controller import CascadedPIDController, run_pid_episode


@pytest.fixture
def env():
    e = QuadcopterEnv()
    yield e
    e.close()  # always release the PyBullet client, even if the test fails


# --------------------------------------------------------------------------
# The test that was asked for: 100 random steps, shapes, no physics errors.
# --------------------------------------------------------------------------
def test_random_rollout_100_steps(env):
    obs, info = env.reset(seed=42)
    assert obs.shape == env.observation_space.shape == (QuadcopterWaypointEnv.OBS_DIM,)
    assert obs.dtype == np.float32

    env.action_space.seed(42)
    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert obs.shape == (QuadcopterWaypointEnv.OBS_DIM,)
        assert np.all(np.isfinite(obs)), "physics produced NaN/inf"
        assert isinstance(reward, float) and np.isfinite(reward)
        assert isinstance(terminated, bool) and isinstance(truncated, bool)

        # Random actions crash quickly -- that's expected. Reset and keep
        # going so we exercise reset-after-termination as well.
        if terminated or truncated:
            obs, info = env.reset()
            assert obs.shape == (QuadcopterWaypointEnv.OBS_DIM,)


# --------------------------------------------------------------------------
# Extra tests: API compliance, determinism, physics sanity.
# --------------------------------------------------------------------------
def test_gymnasium_api_compliance(env):
    # Gymnasium's own checker: spaces, dtypes, seeding, reset/step signatures.
    check_env(env, skip_render_check=True)


def test_seeding_is_deterministic():
    def rollout(seed):
        e = QuadcopterWaypointEnv()
        obs, _ = e.reset(seed=seed)
        traj = [obs]
        for _ in range(20):
            obs, *_ = e.step(np.zeros(4, dtype=np.float32))
            traj.append(obs)
        e.close()
        return np.array(traj)

    np.testing.assert_allclose(rollout(7), rollout(7))


def test_quaternion_is_unit_and_canonical(env):
    obs, _ = env.reset(seed=0)
    q = obs[QuadcopterWaypointEnv.OBS_QUAT]
    assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-5)
    assert q[3] >= 0.0


def test_mixer_matrix_signs():
    A = mixer_matrix(QuadParams())
    # Equal thrust -> pure lift, no torque.
    w = A @ np.ones(4)
    assert w[0] == pytest.approx(4.0) and np.allclose(w[1:], 0.0)
    # More thrust on the back motors (M2, M3) -> positive pitch (nose down).
    assert (A @ np.array([0, 0, 1, 1]))[2] > 0
    # More thrust on the left motors (M0, M3) -> positive roll.
    assert (A @ np.array([1, 0, 0, 1]))[1] > 0


def test_hover_action_holds_altitude(env):
    """Open-loop hover thrust should keep the drone roughly in place for 1 s."""
    obs, _ = env.reset(seed=0)
    z0 = obs[2]
    hover = env.thrusts_to_action(np.full(4, env.params.hover_thrust_per_motor))
    for _ in range(env.ctrl_freq):  # 1 second
        obs, _, terminated, _, _ = env.step(hover)
        assert not terminated
    assert abs(obs[2] - z0) < 0.05


def test_zero_thrust_falls_like_gravity(env):
    """Motors off -> free fall (minus a little drag and motor spin-down)."""
    obs, _ = env.reset(seed=0)
    z0 = obs[2]
    off = -np.ones(4, dtype=np.float32)
    n = env.ctrl_freq // 4  # 0.25 s
    for _ in range(n):
        obs, *_ = env.step(off)
    t = n * env.ctrl_dt
    free_fall_drop = 0.5 * env.params.gravity * t**2
    drop = z0 - obs[2]
    # Motor lag means thrust decays over ~tau, so the drop is a bit less than
    # ideal free fall, but it must be most of it.
    assert 0.7 * free_fall_drop < drop <= free_fall_drop + 1e-3


def test_pid_reaches_waypoints():
    """End-to-end: the PID baseline should fly a simple course without crashing."""
    env = QuadcopterWaypointEnv()
    course = np.array([[1.0, 0.0, 1.5], [0.0, 1.0, 1.0]])
    result = run_pid_episode(env, waypoints=course, verbose=False)
    env.close()
    assert result["crash_reason"] == ""
    assert result["success"], result


def test_pid_output_is_valid_thrust(env):
    env.reset(seed=0)
    ctrl = CascadedPIDController(env.params, dt=env.ctrl_dt)
    thrusts = ctrl.compute(env.get_state(), np.array([5.0, -5.0, 3.0]))  # far target
    assert thrusts.shape == (4,)
    assert np.all(thrusts >= 0) and np.all(thrusts <= env.params.max_thrust_per_motor)
