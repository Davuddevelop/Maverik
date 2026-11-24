"""
Cascaded PID flight controller (baseline for sanity-checking the physics).

Cascade structure (outer loops are slower, inner loops faster):

    position error --P--> velocity setpoint
    velocity error --PID-> acceleration setpoint
                            |-- vertical part  -> collective thrust F_z
                            '-- horizontal part -> desired roll / pitch
    attitude error --P---> body-rate setpoint
    rate error     --P---> angular acceleration -> body torque (tau = I*alpha + w x Iw)
    [F_z, tau] --inv(mixer)--> 4 motor thrusts [N]

Why cascade? Each loop only has to control a (roughly) first-order or
integrator-like plant, which is easy to tune with P/PI. The rule of thumb is
that each outer loop should be ~3-5x slower (lower bandwidth) than the loop
inside it, so the inner loop looks "instantaneous" from the outer loop's
point of view. Default bandwidths below: rate 20 rad/s > attitude 6 > velocity 3 > position 1.5.

All gains are expressed in *natural units* (1/s, i.e. bandwidth) and are
multiplied by mass / inertia internally, so the same gains roughly transfer
to a different airframe if you change QuadParams.

This is the PX4 / Crazyflie-style architecture, with small-angle
simplifications documented inline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from env import QuadParams, mixer_matrix


@dataclass
class PIDGains:
    # Position loop (P only): v_sp = kp_pos * (p_des - p)
    kp_pos: np.ndarray = None  # type: ignore[assignment]
    max_vel: float = 1.0                    # [m/s] clamp on velocity setpoint

    # Velocity loop (PID): a_sp = kp*e_v + ki*int(e_v) - kd*d(v)/dt
    kp_vel: np.ndarray = None  # type: ignore[assignment]
    ki_vel: np.ndarray = None  # type: ignore[assignment]
    kd_vel: np.ndarray = None  # type: ignore[assignment]
    max_int_vel: float = 2.0                # anti-windup clamp on integral [m/s * s]
    max_tilt: float = np.deg2rad(30.0)      # clamp on commanded roll/pitch

    # Attitude loop (P): rate_sp = kp_att * angle_error
    kp_att: np.ndarray = None  # type: ignore[assignment]
    max_rate: float = 6.0                   # [rad/s]

    # Rate loop (P): alpha_sp = kp_rate * (rate_sp - omega)
    kp_rate: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self):
        # Dataclasses can't have mutable (np.ndarray) defaults, hence this.
        def default(v, x):
            return np.asarray(x, dtype=float) if v is None else np.asarray(v, dtype=float)

        self.kp_pos = default(self.kp_pos, [1.5, 1.5, 2.0])
        self.kp_vel = default(self.kp_vel, [3.0, 3.0, 4.0])
        self.ki_vel = default(self.ki_vel, [0.5, 0.5, 1.0])
        self.kd_vel = default(self.kd_vel, [0.0, 0.0, 0.0])
        self.kp_att = default(self.kp_att, [6.0, 6.0, 3.0])
        self.kp_rate = default(self.kp_rate, [20.0, 20.0, 10.0])


def _wrap_angle(a: float) -> float:
    """Wrap to (-pi, pi] so a yaw error of 350 deg becomes -10 deg."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class CascadedPIDController:
    def __init__(self, params: QuadParams, dt: float, gains: PIDGains | None = None):
        self.params = params
        self.dt = dt
        self.gains = gains or PIDGains()
        self.inertia = np.array(params.inertia)
        # inv(A): body wrench [F_z, tau_x, tau_y, tau_z] -> motor thrusts.
        # A is square and full-rank for a quad, so this is exact. (For a
        # hexacopter A is 4x6 and you'd use a pseudo-inverse instead.)
        self.A_inv = np.linalg.inv(mixer_matrix(params))
        self.reset()

    def reset(self) -> None:
        self.int_vel = np.zeros(3)
        self.prev_vel = None

    def compute(
        self,
        state: dict[str, np.ndarray],
        target_pos: np.ndarray,
        target_yaw: float = 0.0,
    ) -> np.ndarray:
        """
        Args:
            state: dict from QuadcopterWaypointEnv.get_state() (needs keys
                   pos, vel, euler, ang_vel_body).
            target_pos: desired position, world frame [m].
            target_yaw: desired heading [rad].
        Returns:
            Four motor thrusts [N], clipped to [0, max_thrust_per_motor].
        """
        g, prm = self.gains, self.params
        pos, vel = state["pos"], state["vel"]
        roll, pitch, yaw = state["euler"]
        omega = state["ang_vel_body"]
        grav = prm.gravity

        # ---------------- 1. Position loop (P) ----------------
        vel_sp = g.kp_pos * (np.asarray(target_pos) - pos)
        # Clamp the *norm* (not each axis) so diagonal flights aren't faster.
        speed = np.linalg.norm(vel_sp)
        if speed > g.max_vel:
            vel_sp *= g.max_vel / speed

        # ---------------- 2. Velocity loop (PID) ----------------
        e_vel = vel_sp - vel
        self.int_vel = np.clip(self.int_vel + e_vel * self.dt, -g.max_int_vel, g.max_int_vel)
        # Derivative on measurement (not on error) avoids a "derivative kick"
        # when the setpoint jumps (e.g. a new waypoint).
        dvel = np.zeros(3) if self.prev_vel is None else (vel - self.prev_vel) / self.dt
        self.prev_vel = vel.copy()
        acc_sp = g.kp_vel * e_vel + g.ki_vel * self.int_vel - g.kd_vel * dvel

        # ---------------- 3. Acceleration -> thrust + attitude ----------------
        # Newton: m * a = R @ [0, 0, F_z] - m * g * e_z
        # For a tilted drone only cos(roll)cos(pitch) of the thrust points up,
        # so we scale up the collective thrust to keep altitude while tilted.
        # The 0.5 floor avoids dividing by ~0 if something goes very wrong.
        cos_tilt = max(np.cos(roll) * np.cos(pitch), 0.5)
        f_z = prm.mass * (grav + acc_sp[2]) / cos_tilt

        # Small-angle inversion: horizontal accel ~ g * tilt. Rotate the
        # desired world-frame acceleration into the heading frame (yaw only),
        # then:  pitch (+) -> accelerate +x_heading,  roll (+) -> accelerate -y_heading
        cy, sy = np.cos(yaw), np.sin(yaw)
        ax_h = cy * acc_sp[0] + sy * acc_sp[1]
        ay_h = -sy * acc_sp[0] + cy * acc_sp[1]
        pitch_sp = np.clip(ax_h / grav, -g.max_tilt, g.max_tilt)
        roll_sp = np.clip(-ay_h / grav, -g.max_tilt, g.max_tilt)

        # ---------------- 4. Attitude loop (P) ----------------
        # Small-angle approximation: Euler-angle errors ~ body-axis rotation
        # errors. Fine for |tilt| < ~30 deg; for aggressive flight use a
        # quaternion / SO(3) error instead (Lee, Leok & McClamroch 2010).
        e_att = np.array([roll_sp - roll, pitch_sp - pitch, _wrap_angle(target_yaw - yaw)])
        rate_sp = np.clip(g.kp_att * e_att, -g.max_rate, g.max_rate)

        # ---------------- 5. Rate loop (P) -> torque ----------------
        # Euler's rotation equation: I * domega/dt + omega x (I omega) = tau
        # => tau = I * alpha_sp + omega x (I omega)   (feedback-linearizing)
        alpha_sp = g.kp_rate * (rate_sp - omega)
        tau = self.inertia * alpha_sp + np.cross(omega, self.inertia * omega)

        # ---------------- 6. Allocation (inverse mixer) ----------------
        thrusts = self.A_inv @ np.concatenate([[f_z], tau])
        # Simple clipping. Note: when motors saturate, clipping distorts the
        # wrench (you may lose roll authority). Production controllers
        # prioritize attitude over yaw/thrust ("airmode" / desaturation).
        return np.clip(thrusts, 0.0, prm.max_thrust_per_motor)


# ---------------------------------------------------------------------------
# Demo: fly a fixed waypoint course with the PID (physics sanity check).
#   python pid_controller.py           -> headless, prints a trace
#   python pid_controller.py --gui     -> opens the PyBullet GUI
# ---------------------------------------------------------------------------
def run_pid_episode(env, waypoints=None, seed: int = 0, verbose: bool = True) -> dict:
    options = {"waypoints": waypoints} if waypoints is not None else None
    obs, info = env.reset(seed=seed, options=options)
    ctrl = CascadedPIDController(env.params, dt=env.ctrl_dt)
    total_reward, steps = 0.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        thrusts = ctrl.compute(env.get_state(), env.current_waypoint)
        obs, reward, terminated, truncated, info = env.step(env.thrusts_to_action(thrusts))
        total_reward += reward
        steps += 1
        if verbose and steps % env.ctrl_freq == 0:  # once per simulated second
            s = env.get_state()
            print(
                f"t={steps / env.ctrl_freq:5.1f}s  pos={np.round(s['pos'], 2)}  "
                f"wp#{info['waypoint_index']} d={info['distance_to_waypoint']:.2f}m  "
                f"tilt={np.rad2deg(np.arccos(s['rot'][2, 2])):4.1f}deg"
            )
    result = {
        "steps": steps,
        "return": total_reward,
        "success": info.get("is_success", False),
        "crash_reason": info.get("crash_reason", ""),
        "waypoints_reached": info["waypoint_index"],
    }
    if verbose:
        print(result)
    return result


if __name__ == "__main__":
    import argparse

    from env import QuadcopterWaypointEnv

    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()

    env = QuadcopterWaypointEnv(render_mode="human" if args.gui else None)
    course = np.array([[1.0, 0.0, 1.5], [1.0, 1.0, 1.0], [-1.0, -1.0, 1.2]])
    run_pid_episode(env, waypoints=course)
    env.close()
