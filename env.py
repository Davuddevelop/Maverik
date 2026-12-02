"""
Quadcopter waypoint-navigation environment (Gymnasium + PyBullet).

Architecture overview
---------------------
PyBullet is used ONLY as a rigid-body integrator + collision checker. All of
the quadcopter-specific physics (motor lag, RPM -> thrust, drag, torque
mixing) is computed here in numpy and pushed into PyBullet as external forces
and torques every physics sub-step. This keeps the drone model transparent,
testable, and easy to swap out (e.g. for a bigger airframe or a different
motor model) without touching URDF files.

    action (normalized, [-1,1]^4)
        -> commanded thrust per motor  [N]
        -> commanded rotor speed       [RPM]       (inverse of T = kf * w^2)
        -> first-order motor lag       [RPM]       (motor dynamics)
        -> actual thrust / drag torque per motor
        -> body wrench (F_z, tau_x, tau_y, tau_z)  (mixer matrix)
        -> + aerodynamic drag
        -> PyBullet applyExternalForce / Torque (world frame)
        -> stepSimulation()  (gravity + contact handled by PyBullet)

Coordinate conventions (read these before touching any math!)
------------------------------------------------------------
* World frame: ENU-like, z points UP, gravity is -z.
* Body frame: x forward, y left, z up (along the thrust axis).
* R (3x3) rotates body-frame vectors into the world frame: v_w = R @ v_b.
* PyBullet quaternions are ordered [x, y, z, w]  (scalar LAST).
* Motor layout ("X" configuration, seen from above, nose = +x):

          M0 (CW)    M1 (CCW)
              \\     //
               [body]          +x (forward) is "up" on this diagram
              //     \\         +y (left)    is "left" on this diagram
          M3 (CCW)   M2 (CW)

  M0 front-left, M1 front-right, M2 back-right, M3 back-left.
  Diagonal pairs spin the same way, so their yaw reaction torques cancel
  at hover.

Default physical parameters are those of a Bitcraze Crazyflie 2.x (27 g
nano-quad), which is well documented in the literature (e.g. Förster 2015,
"System Identification of the Crazyflie 2.0"). Swap in your own airframe via
QuadParams.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces
from pybullet_utils import bullet_client


# ---------------------------------------------------------------------------
# Physical parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuadParams:
    """All physical constants of the airframe. Units are SI unless noted."""

    mass: float = 0.027                     # [kg]
    arm_length: float = 0.0397              # [m] center -> motor distance
    inertia: tuple[float, float, float] = (1.4e-5, 1.4e-5, 2.17e-5)  # [kg m^2] diag(Ixx, Iyy, Izz)

    # --- Rotor model --------------------------------------------------------
    # Static thrust of a propeller scales with the square of its speed:
    #       T = kf * w^2      (w in RPM here, so kf has units N / RPM^2)
    # The aerodynamic drag torque on the propeller follows the same law:
    #       Q = km * w^2      (N m / RPM^2)
    # Physically both come from blade-element theory: lift and drag on each
    # blade element scale with (local airspeed)^2 = (w * r)^2.
    kf: float = 3.16e-10
    km: float = 7.94e-12
    thrust_to_weight: float = 2.25          # max total thrust / weight

    # First-order motor time constant [s]. The rotor cannot change speed
    # instantly (rotor inertia + ESC/motor electrical dynamics):
    #       dw/dt = (w_cmd - w) / tau
    motor_tau: float = 0.02

    # --- Aerodynamic drag (body frame, per axis) ----------------------------
    # F_drag_b = -(c_lin * v_b + c_quad * |v_b| * v_b)
    # The linear term approximates rotor "induced drag" / blade flapping
    # (dominant at low speed for small quads); the quadratic term is classic
    # parasitic (form) drag 0.5 * rho * Cd * A * v^2. These are rough
    # numbers -- identify them from flight logs for a real airframe.
    drag_lin: tuple[float, float, float] = (0.0056, 0.0056, 0.0062)   # [N / (m/s)]
    drag_quad: tuple[float, float, float] = (0.0018, 0.0018, 0.0060)  # [N / (m/s)^2]
    # Rotational damping: tau_drag_b = -c_rot * omega_b
    drag_rot: tuple[float, float, float] = (2e-6, 2e-6, 4e-6)          # [N m / (rad/s)]

    gravity: float = 9.81                   # [m/s^2]

    # --- Derived quantities (computed, not passed in) -----------------------
    @property
    def weight(self) -> float:
        return self.mass * self.gravity

    @property
    def hover_thrust_per_motor(self) -> float:
        return self.weight / 4.0

    @property
    def max_thrust_per_motor(self) -> float:
        return self.thrust_to_weight * self.hover_thrust_per_motor

    @property
    def hover_rpm(self) -> float:
        # Solve m*g/4 = kf * w^2 for w.
        return float(np.sqrt(self.hover_thrust_per_motor / self.kf))

    @property
    def max_rpm(self) -> float:
        return float(np.sqrt(self.max_thrust_per_motor / self.kf))


def mixer_matrix(params: QuadParams) -> np.ndarray:
    """
    The "mixer" maps the four motor thrusts T = [T0..T3] to the body wrench
    W = [F_z, tau_x, tau_y, tau_z]:      W = A @ T

    Derivation (body frame, a = arm_length / sqrt(2) for an X layout):
      Motor positions r_i = (x_i, y_i, 0):
        M0 (+a, +a)  M1 (+a, -a)  M2 (-a, -a)  M3 (-a, +a)
      Each motor produces force f_i = (0, 0, T_i), so its torque is
        r_i x f_i = (y_i * T_i, -x_i * T_i, 0)
      Yaw: a propeller spinning CCW (seen from above) has aerodynamic drag
      torque pushing it CW, which the motor transfers to the body as -z
      torque; CW propellers give +z. With Q_i = (km/kf) * T_i:
        tau_z = (km/kf) * ( T0 - T1 + T2 - T3 )      (M0, M2 are CW)

    This function is the single source of truth for motor geometry: the env
    uses A to compute torques, the PID uses inv(A) to allocate them.
    """
    a = params.arm_length / np.sqrt(2.0)
    c = params.km / params.kf  # yaw-torque-per-newton-of-thrust [m]
    return np.array(
        [
            [1.0, 1.0, 1.0, 1.0],  # F_z   = sum of thrusts
            [a, -a, -a, a],        # tau_x (roll)  : left motors (M0, M3) up -> +roll
            [-a, -a, a, a],        # tau_y (pitch) : back motors (M2, M3) up -> nose down (+pitch)
            [c, -c, c, -c],        # tau_z (yaw)   : CW motors (M0, M2) -> +yaw
        ]
    )


# ---------------------------------------------------------------------------
# Reward / task configuration
# ---------------------------------------------------------------------------
@dataclass
class TaskConfig:
    """Everything that defines the *task* (as opposed to the *physics*)."""

    episode_seconds: float = 15.0
    n_waypoints: int = 3
    waypoint_low: tuple[float, float, float] = (-1.5, -1.5, 0.5)   # sampling box [m]
    waypoint_high: tuple[float, float, float] = (1.5, 1.5, 2.0)
    waypoint_radius: float = 0.15          # "reached" if closer than this [m]
    start_pos: tuple[float, float, float] = (0.0, 0.0, 1.0)
    start_pos_noise: float = 0.1           # uniform +- noise on start pos [m]

    # Hard limits -> episode terminates (the "crash" set)
    arena_half_xy: float = 3.0             # [m]
    max_altitude: float = 3.5              # [m]
    max_tilt_rad: float = np.deg2rad(80.0) # beyond this we call it a flip

    # Soft limits -> penalized but not terminated (the "stable flight envelope")
    soft_max_speed: float = 2.0            # [m/s]
    soft_max_tilt_rad: float = np.deg2rad(35.0)
    soft_max_ang_rate: float = 6.0         # [rad/s]

    # Reward weights (see QuadcopterWaypointEnv._compute_reward for meaning)
    w_proximity: float = 1.0
    proximity_scale: float = 1.0           # [m] length scale of exp(-d / scale)
    # Second, sharp kernel for *terminal precision*. The coarse kernel above
    # is almost flat near the target (20 cm -> 0 cm only gains 0.18), so the
    # agent has no reason to correct small errors. This one gains 0.86 over
    # the same distance.
    # EXPERIMENT RESULT (500k steps, same seed): did NOT improve terminal
    # precision (median hold error 19 cm without vs 24 cm with). The error is
    # a steady-state bias of the memoryless policy, not a missing incentive --
    # see evaluate.py. Disabled by default; kept as a knob.
    w_precision: float = 0.0
    precision_scale: float = 0.1           # [m]
    w_progress: float = 10.0
    w_waypoint_bonus: float = 10.0
    w_tilt: float = 0.2
    w_ang_rate: float = 0.01
    w_action_smooth: float = 0.02
    w_envelope: float = 0.5
    w_crash: float = 20.0


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
class QuadcopterWaypointEnv(gym.Env):
    """
    Observation (16-dim, float32):
        [0:3]   position (world)                         [m]
        [3:6]   linear velocity (world)                  [m/s]
        [6:10]  orientation quaternion [x, y, z, w]      (w >= 0 canonicalized)
        [10:13] angular velocity (BODY frame)            [rad/s]
        [13:16] vector from drone to current waypoint    [m]   (world)

    Why the extra waypoint vector? A policy is a function of its observation
    only. If the target is not in the observation, the agent literally cannot
    know where to fly -- it would have to memorize a single fixed waypoint.
    Giving the *relative* vector (instead of absolute target coordinates)
    makes the task translation-invariant, which generalizes much better.

    Why body-frame angular velocity? That's what a gyro (IMU) measures on a
    real drone, and it's the natural input for attitude stabilization.

    Action (4-dim, float32 in [-1, 1]):
        Normalized thrust command per motor. -1 -> 0 N, +1 -> max thrust.
        Use `thrusts_to_action` / `action_to_thrusts` to convert.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 48}

    # Index slices into the observation vector -- import these instead of
    # hard-coding numbers in downstream code.
    OBS_POS = slice(0, 3)
    OBS_VEL = slice(3, 6)
    OBS_QUAT = slice(6, 10)
    OBS_ANG_VEL = slice(10, 13)
    OBS_WP_REL = slice(13, 16)
    OBS_DIM = 16

    def __init__(
        self,
        render_mode: str | None = None,
        params: QuadParams | None = None,
        task: TaskConfig | None = None,
        sim_freq: int = 240,
        ctrl_freq: int = 48,
    ):
        super().__init__()
        if sim_freq % ctrl_freq != 0:
            raise ValueError("sim_freq must be an integer multiple of ctrl_freq")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode {render_mode!r}")

        self.render_mode = render_mode
        self.params = params or QuadParams()
        self.task = task or TaskConfig()

        # Two clocks: physics integrates at sim_freq (small dt -> stable
        # integration of stiff rotational dynamics), the agent acts at
        # ctrl_freq (the action is held constant -- zero-order hold -- for
        # `substeps` physics steps).
        self.sim_freq = sim_freq
        self.ctrl_freq = ctrl_freq
        self.sim_dt = 1.0 / sim_freq
        self.ctrl_dt = 1.0 / ctrl_freq
        self.substeps = sim_freq // ctrl_freq
        self.max_steps = int(self.task.episode_seconds * ctrl_freq)
        self.metadata["render_fps"] = ctrl_freq

        # Pre-compute constant matrices.
        self.A = mixer_matrix(self.params)
        self.inertia = np.array(self.params.inertia)
        self._drag_lin = np.array(self.params.drag_lin)
        self._drag_quad = np.array(self.params.drag_quad)
        self._drag_rot = np.array(self.params.drag_rot)
        # Exact discretization of the first-order motor lag over one sim step:
        #   w[k+1] = w[k] + alpha * (w_cmd - w[k]),  alpha = 1 - exp(-dt / tau)
        # (Using alpha = dt/tau -- forward Euler -- would go unstable if
        # someone ever set tau < dt; the exponential form never does.)
        self._motor_alpha = 1.0 - np.exp(-self.sim_dt / self.params.motor_tau)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self.OBS_DIM,), dtype=np.float32
        )

        # One BulletClient per env instance: lets you run many envs in the
        # same process (e.g. DummyVecEnv, or pytest) without them sharing
        # one global physics world.
        connection = p.GUI if render_mode == "human" else p.DIRECT
        self._p = bullet_client.BulletClient(connection_mode=connection)
        self._p.setAdditionalSearchPath(pybullet_data.getDataPath())
        if render_mode == "human":
            self._p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

        # State that is (re)initialized in reset()
        self.drone_id: int = -1
        self.plane_id: int = -1
        self.rpm = np.zeros(4)
        self.waypoints = np.zeros((self.task.n_waypoints, 3))
        self.wp_index = 0
        self.step_count = 0
        self.prev_action = np.zeros(4, dtype=np.float32)
        self.prev_dist = 0.0
        self._wp_visual_ids: list[int] = []

    # ------------------------------------------------------------------ #
    # Action conversions (public so controllers / tests can use them)
    # ------------------------------------------------------------------ #
    def action_to_thrusts(self, action: np.ndarray) -> np.ndarray:
        """[-1, 1] -> [0, T_max] newtons, linear map."""
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return (a + 1.0) * 0.5 * self.params.max_thrust_per_motor

    def thrusts_to_action(self, thrusts: np.ndarray) -> np.ndarray:
        """Inverse of action_to_thrusts (clipped to the valid range)."""
        t = np.clip(thrusts, 0.0, self.params.max_thrust_per_motor)
        return (2.0 * t / self.params.max_thrust_per_motor - 1.0).astype(np.float32)

    @property
    def current_waypoint(self) -> np.ndarray:
        return self.waypoints[min(self.wp_index, len(self.waypoints) - 1)]

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)  # seeds self.np_random

        pb = self._p
        pb.resetSimulation()
        pb.setGravity(0, 0, -self.params.gravity)
        pb.setTimeStep(self.sim_dt)
        self.plane_id = pb.loadURDF("plane.urdf")
        self.drone_id = self._create_drone_body()

        # Randomized start position near the configured start point.
        start = np.array(self.task.start_pos) + self.np_random.uniform(
            -self.task.start_pos_noise, self.task.start_pos_noise, size=3
        )
        pb.resetBasePositionAndOrientation(self.drone_id, start.tolist(), [0, 0, 0, 1])
        pb.resetBaseVelocity(self.drone_id, [0, 0, 0], [0, 0, 0])

        # Start with rotors already spinning at hover speed. If they started
        # at 0 the drone would drop ~motor_tau seconds before thrust builds
        # up, which makes early RL exploration crash constantly.
        self.rpm = np.full(4, self.params.hover_rpm)

        # Sample waypoints. `options={"waypoints": array}` lets you inject a
        # fixed course (handy for evaluation and the PID demo).
        if options is not None and "waypoints" in options:
            self.waypoints = np.atleast_2d(np.asarray(options["waypoints"], dtype=np.float64))
        else:
            self.waypoints = self.np_random.uniform(
                self.task.waypoint_low, self.task.waypoint_high, size=(self.task.n_waypoints, 3)
            )
        self.wp_index = 0
        self.step_count = 0
        self.prev_action = self.thrusts_to_action(np.full(4, self.params.hover_thrust_per_motor))

        state = self.get_state()
        self.prev_dist = float(np.linalg.norm(self.current_waypoint - state["pos"]))

        if self.render_mode == "human":
            self._draw_waypoints()

        return self._build_obs(state), self._build_info(state)

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        thrust_cmd = self.action_to_thrusts(action)

        # Thrust command -> rotor speed command by inverting T = kf * w^2.
        rpm_cmd = np.sqrt(thrust_cmd / self.params.kf)

        # Zero-order hold: the same command is applied for every sub-step,
        # but motor lag and forces are re-evaluated each sub-step.
        for _ in range(self.substeps):
            self._physics_substep(rpm_cmd)

        self.step_count += 1
        state = self.get_state()

        # --- Waypoint bookkeeping -----------------------------------------
        dist = float(np.linalg.norm(self.current_waypoint - state["pos"]))
        reached = dist < self.task.waypoint_radius
        if reached:
            self.wp_index += 1
        all_done = self.wp_index >= len(self.waypoints)

        # --- Termination ---------------------------------------------------
        crashed, crash_reason = self._check_crash(state)

        reward, components = self._compute_reward(state, action, dist, reached, crashed)

        # If we advanced to a new waypoint, the "previous distance" for the
        # progress term must be measured to the NEW waypoint. Otherwise the
        # next step would see a huge negative progress (distance jumped from
        # ~0.15 m to e.g. 2 m) and the agent would learn that reaching a
        # waypoint is bad!
        self.prev_dist = (
            float(np.linalg.norm(self.current_waypoint - state["pos"])) if reached else dist
        )
        self.prev_action = action

        terminated = crashed or all_done
        truncated = (not terminated) and self.step_count >= self.max_steps

        info = self._build_info(state)
        info["reward_components"] = components
        info["crash_reason"] = crash_reason
        if terminated or truncated:
            # SB3's EvalCallback reads `is_success` at episode end and logs
            # a success rate to TensorBoard automatically.
            info["is_success"] = bool(all_done)

        if self.render_mode == "human":
            if reached and not all_done:
                self._draw_waypoints()
            time.sleep(self.ctrl_dt)

        return self._build_obs(state), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None  # "human" mode renders continuously through the GUI
        pos = self.get_state()["pos"]
        view = self._p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=pos.tolist(), distance=1.5, yaw=45, pitch=-25, roll=0, upAxisIndex=2
        )
        proj = self._p.computeProjectionMatrixFOV(fov=60, aspect=4 / 3, nearVal=0.05, farVal=20)
        _, _, rgba, _, _ = self._p.getCameraImage(320, 240, view, proj)
        return np.asarray(rgba, dtype=np.uint8).reshape(240, 320, 4)[:, :, :3]

    def close(self):
        if getattr(self, "_p", None) is not None:
            try:
                self._p.disconnect()
            except p.error:
                pass
            self._p = None

    # ------------------------------------------------------------------ #
    # Physics
    # ------------------------------------------------------------------ #
    def _create_drone_body(self) -> int:
        """Build the rigid body programmatically (no URDF file needed)."""
        pb = self._p
        half = [self.params.arm_length, self.params.arm_length, 0.01]
        col = pb.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = pb.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.2, 0.2, 0.8, 1])
        body = pb.createMultiBody(
            baseMass=self.params.mass,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=list(self.task.start_pos),
        )
        # IMPORTANT: PyBullet auto-computes inertia from the collision box and
        # applies default linear/angular damping of 0.04. Both would silently
        # override our model, so we set inertia explicitly and zero the
        # damping (drag is modeled ourselves, below).
        pb.changeDynamics(
            body,
            -1,
            localInertiaDiagonal=list(self.params.inertia),
            linearDamping=0.0,
            angularDamping=0.0,
        )
        return body

    def _physics_substep(self, rpm_cmd: np.ndarray) -> None:
        pb = self._p
        prm = self.params

        # 1) Motor lag (first-order, exact discretization).
        self.rpm = self.rpm + self._motor_alpha * (rpm_cmd - self.rpm)

        # 2) Rotor speed -> per-motor thrust.
        thrusts = prm.kf * self.rpm**2

        # 3) Mixer: thrusts -> body wrench [F_z, tau_x, tau_y, tau_z].
        wrench = self.A @ thrusts
        f_thrust_b = np.array([0.0, 0.0, wrench[0]])
        tau_b = wrench[1:].copy()

        # 4) Read state and rotation matrix.
        pos, quat = pb.getBasePositionAndOrientation(self.drone_id)
        vel_w, omega_w = pb.getBaseVelocity(self.drone_id)
        R = np.array(pb.getMatrixFromQuaternion(quat)).reshape(3, 3)
        v_b = R.T @ np.asarray(vel_w)        # world -> body
        omega_b = R.T @ np.asarray(omega_w)

        # 5) Aerodynamic drag in the body frame (per-axis coefficients make
        #    sense only in the body frame, where the airframe shape is fixed).
        f_drag_b = -(self._drag_lin * v_b + self._drag_quad * np.abs(v_b) * v_b)
        tau_b += -self._drag_rot * omega_b

        # 6) Push into PyBullet in WORLD frame. (Applying torques in
        #    LINK_FRAME on the base link has historically been buggy in
        #    PyBullet, so we rotate ourselves.) Forces are applied at the COM,
        #    so they produce no extra torque. External forces are cleared by
        #    PyBullet after every stepSimulation(), hence re-applying them
        #    every sub-step.
        f_w = R @ (f_thrust_b + f_drag_b)
        tau_w = R @ tau_b
        pb.applyExternalForce(self.drone_id, -1, f_w.tolist(), list(pos), p.WORLD_FRAME)
        pb.applyExternalTorque(self.drone_id, -1, tau_w.tolist(), p.WORLD_FRAME)

        # 7) Integrate (gravity, rigid-body dynamics incl. gyroscopic terms,
        #    and ground contact are handled by Bullet).
        pb.stepSimulation()

    def get_state(self) -> dict[str, np.ndarray]:
        """Full state in a structured form -- used by obs, reward, and the PID."""
        pos, quat = self._p.getBasePositionAndOrientation(self.drone_id)
        vel_w, omega_w = self._p.getBaseVelocity(self.drone_id)
        quat = np.asarray(quat)
        R = np.array(self._p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        return {
            "pos": np.asarray(pos),
            "vel": np.asarray(vel_w),
            "quat": quat,                          # [x, y, z, w]
            "rot": R,
            "euler": np.asarray(self._p.getEulerFromQuaternion(quat)),  # roll, pitch, yaw
            "ang_vel_body": R.T @ np.asarray(omega_w),
            "rpm": self.rpm.copy(),
        }

    # ------------------------------------------------------------------ #
    # Observation / reward / termination
    # ------------------------------------------------------------------ #
    def _build_obs(self, state: dict[str, np.ndarray]) -> np.ndarray:
        quat = state["quat"]
        # q and -q encode the same rotation. Forcing w >= 0 removes that
        # discontinuity so the network doesn't see two different inputs for
        # the same attitude.
        if quat[3] < 0:
            quat = -quat
        wp_rel = self.current_waypoint - state["pos"]
        return np.concatenate(
            [state["pos"], state["vel"], quat, state["ang_vel_body"], wp_rel]
        ).astype(np.float32)

    def _build_info(self, state: dict[str, np.ndarray]) -> dict[str, Any]:
        return {
            "waypoint_index": self.wp_index,
            "current_waypoint": self.current_waypoint.copy(),
            "distance_to_waypoint": float(np.linalg.norm(self.current_waypoint - state["pos"])),
        }

    @staticmethod
    def _tilt_angle(R: np.ndarray) -> float:
        # Angle between body z and world z: cos(tilt) = (R @ e_z) . e_z = R[2, 2]
        return float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))

    def _check_crash(self, state: dict[str, np.ndarray]) -> tuple[bool, str]:
        t = self.task
        pos = state["pos"]
        if len(self._p.getContactPoints(self.drone_id, self.plane_id)) > 0:
            return True, "ground_contact"
        if self._tilt_angle(state["rot"]) > t.max_tilt_rad:
            return True, "flipped"
        if abs(pos[0]) > t.arena_half_xy or abs(pos[1]) > t.arena_half_xy:
            return True, "out_of_bounds_xy"
        if pos[2] > t.max_altitude:
            return True, "out_of_bounds_z"
        return False, ""

    def _compute_reward(
        self,
        state: dict[str, np.ndarray],
        action: np.ndarray,
        dist: float,
        reached: bool,
        crashed: bool,
    ) -> tuple[float, dict[str, float]]:
        """
        Dense reward = sum of the following terms (all per control step):

        proximity  = +w * exp(-d / scale)          in (0, w]
        precision  = +w * exp(-d / 0.1 m)          in (0, w]
            Two kernels = gradient at two length scales. A single wide kernel
            guides the drone from far away but is ~flat within a few cm; a
            single narrow kernel is sharp up close but ~0 (no signal) when
            far away. Summing them gives a useful slope everywhere.
            Both are always POSITIVE. This is deliberate: if every step gave a
            negative reward (e.g. -d), then ending the episode early by
            crashing would *increase* the return, and PPO will happily learn
            to suicide. A positive per-step baseline makes "staying alive and
            close" strictly better than "crash now".

        progress   = +w * (d_prev - d)
            Rewards closing distance. This is a *potential-based* shaping term
            (Ng, Harada & Russell 1999): F = phi(s') - phi(s) with phi = -d.
            Its sum over an episode telescopes to (d_0 - d_T), so it speeds up
            learning without changing which policy is optimal.

        waypoint   = +w on the step a waypoint is reached.

        tilt       = -w * (1 - cos(tilt))           0 when level, 2 upside down
        ang_rate   = -w * ||omega_body||^2          discourages wobble/spinning
        smooth     = -w * ||a_t - a_{t-1}||^2       discourages bang-bang motor
                                                    commands (which a real motor
                                                    can't follow & which heat ESCs)
        envelope   = -w * (normalized excess beyond soft speed / tilt / rate limits)
        crash      = -w on the terminal crash step.
        """
        t = self.task
        R = state["rot"]
        tilt = self._tilt_angle(R)
        speed = float(np.linalg.norm(state["vel"]))
        rate = float(np.linalg.norm(state["ang_vel_body"]))

        envelope_excess = (
            max(0.0, speed - t.soft_max_speed) / t.soft_max_speed
            + max(0.0, tilt - t.soft_max_tilt_rad) / t.soft_max_tilt_rad
            + max(0.0, rate - t.soft_max_ang_rate) / t.soft_max_ang_rate
        )

        c = {
            "proximity": t.w_proximity * float(np.exp(-dist / t.proximity_scale)),
            "precision": t.w_precision * float(np.exp(-dist / t.precision_scale)),
            "progress": t.w_progress * (self.prev_dist - dist),
            "waypoint": t.w_waypoint_bonus if reached else 0.0,
            "tilt": -t.w_tilt * (1.0 - R[2, 2]),
            "ang_rate": -t.w_ang_rate * rate**2,
            "smooth": -t.w_action_smooth * float(np.sum((action - self.prev_action) ** 2)),
            "envelope": -t.w_envelope * envelope_excess,
            "crash": -t.w_crash if crashed else 0.0,
        }
        return sum(c.values()), c

    # ------------------------------------------------------------------ #
    # Visualization helpers (GUI only)
    # ------------------------------------------------------------------ #
    def _draw_waypoints(self) -> None:
        for vid in self._wp_visual_ids:
            self._p.removeBody(vid)
        self._wp_visual_ids = []
        for i, wp in enumerate(self.waypoints):
            color = [0, 1, 0, 0.7] if i == self.wp_index else [1, 0.5, 0, 0.4]
            if i < self.wp_index:
                color = [0.5, 0.5, 0.5, 0.2]
            shape = self._p.createVisualShape(
                p.GEOM_SPHERE, radius=self.task.waypoint_radius, rgbaColor=color
            )
            # baseMass=0 and no collision shape -> purely visual marker.
            self._wp_visual_ids.append(
                self._p.createMultiBody(baseMass=0, baseVisualShapeIndex=shape, basePosition=wp.tolist())
            )


# Short alias used across the project (V0 spec name).
QuadcopterEnv = QuadcopterWaypointEnv

# Optional: register with Gymnasium so `gym.make("QuadWaypoint-v0")` works.
gym.register(id="QuadWaypoint-v0", entry_point=f"{__name__}:QuadcopterWaypointEnv")
