import sys
import os
import pickle

import numpy as np
import tyro
import mujoco
from mujoco import viewer
from scipy.spatial.transform import Rotation as R

sys.path.append(os.path.abspath('../AutonomousDroneMujoco'))
from drone_simulator import DroneSimulator
from pid import PID

ML_MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', '.tmp', 'rollout_model.pkl')
ML_SKIP_THRESHOLD    = 90    # predicted step >= this → skip rollout entirely
ML_SAFETY_BUFFER     = 15    # extra steps added as safety margin


SIM_TIME = 5000              # Maximum simulation steps
HOVER_THRUST = 3.2496        # Motor thrust needed for hover (N)
WAYPOINT_REACH_DIST = 0.2    # Distance threshold to consider a waypoint reached (m)
ROLLOUT_HORIZON_STEPS = 100  # Twin prediction maximum horizon
YAW_DEAD_ZONE_DEG = 45.0     # Yaw error above which forward thrust is fully suppressed
YAW_PARTIAL_DEG = 20.0       # Yaw error above which forward thrust is partially suppressed
YAW_PARTIAL_FACTOR = 0.4     # Forward thrust multiplier in partial-suppression zone
BRAKE_DISTANCE = 1.0         # Distance at which braking begins (m)
BRAKE_MIN_FACTOR = 0.2       # Minimum pitch factor when at zero distance
AVOIDANCE_OFFSET = 0.8       # How far (m) to side-step laterally when a collision is predicted
DETECTION_RADIUS = 2.5       # Obstacle detection range (m)


def xquat_to_euler(xquat: list[float]) -> np.ndarray:
    """Convert MuJoCo quaternion (w, x, y, z) to Euler angles (degrees, xyz order)."""
    return R.from_quat([xquat[1], xquat[2], xquat[3], xquat[0]]).as_euler('xyz', degrees=True)


def build_world(fixed_track: bool, rotated_gates: bool) -> str:
    """Load scene XML and optionally randomize gate positions and rotations."""
    world = open("scene_with_obstacles.xml").read()

    if not fixed_track:
        world = world.replace(
            '<body name="test_obstacle2" pos="-5 0 1">',
            f'<body name="test_obstacle2" pos="-5 {np.random.uniform(-0.6, 0.6)} {np.random.uniform(0.7, 1.3)}">'
        )

        world = world.replace(
            '<body name="red_gate" pos="-2 0 1">',
            f'<body name="red_gate" pos="-2 {np.random.uniform(-0.6, 0.6)} {np.random.uniform(0.7, 1.3)}">'
        )
        world = world.replace(
            '<body name="green_gate" pos="-4 -0.6 1.3">',
            f'<body name="green_gate" pos="-4 {np.random.uniform(-0.6, 0.6)} {np.random.uniform(0.7, 1.3)}">'
        )
        world = world.replace(
            '<body name="blue_gate" pos="-6 0.6 0.7">',
            f'<body name="blue_gate" pos="-6 {np.random.uniform(-0.6, 0.6)} {np.random.uniform(0.7, 1.3)}">'
        )

    if rotated_gates:
        red_angle = np.random.uniform(-45, 45) if not fixed_track else -15
        green_angle = np.random.uniform(-45, 45) if not fixed_track else -30
        blue_angle = np.random.uniform(-45, 45) if not fixed_track else 45
        world = world.replace('<body name="red_gate"', f'<body name="red_gate" euler="0 0 {red_angle}"')
        world = world.replace('<body name="green_gate"', f'<body name="green_gate" euler="0 0 {green_angle}"')
        world = world.replace('<body name="blue_gate"', f'<body name="blue_gate" euler="0 0 {blue_angle}"')

    return world


def build_pid_controllers(timestep: float) -> dict[str, PID]:
    """Create all PID controllers with tuned gains."""
    return {
        "roll":  PID(gain_prop=5.0, gain_int=0.5, gain_der=1.0,  sensor_period=timestep, output_limits=(-1.0, 1.0)),
        "pitch": PID(gain_prop=5.0, gain_int=0.5, gain_der=0.3,  sensor_period=timestep, output_limits=(-1.0, 1.0)),
        "yaw":   PID(gain_prop=5.0, gain_int=0.0, gain_der=0.5,  sensor_period=timestep, output_limits=(-1.0, 1.0)),
        "pos_x": PID(gain_prop=6.0, gain_int=0.2, gain_der=15.0, sensor_period=timestep, output_limits=(-12.0, 12.0)),
        "pos_y": PID(gain_prop=4.0, gain_int=0.2, gain_der=10.0, sensor_period=timestep, output_limits=(-3.0, 3.0)),
        "pos_z": PID(gain_prop=6.0, gain_int=3.0, gain_der=3.0,  sensor_period=timestep, output_limits=(-3.0, 3.0)),
    }


# --- PID Control helpers ---

def compute_pitch_factor(yaw_error_deg: float, dist_to_target: float) -> float:
    """
    Compute forward thrust scale factor.
    Suppresses forward motion when not facing target or when close to it.
    """
    if abs(yaw_error_deg) > YAW_DEAD_ZONE_DEG:
        orientation_factor = 0.0
    elif abs(yaw_error_deg) > YAW_PARTIAL_DEG:
        orientation_factor = YAW_PARTIAL_FACTOR
    else:
        orientation_factor = 1.0

    if dist_to_target < BRAKE_DISTANCE:
        brake_factor = BRAKE_MIN_FACTOR + (1.0 - BRAKE_MIN_FACTOR) * dist_to_target
        return min(orientation_factor, brake_factor)

    return orientation_factor


def global_error_to_body_frame(
    err_x_global: float, err_y_global: float, yaw_rad: float
) -> tuple[float, float]:
    """Rotate global XY position error into the drone's body frame."""
    err_x_body = err_x_global * np.cos(yaw_rad) + err_y_global * np.sin(yaw_rad)
    err_y_body = -err_x_global * np.sin(yaw_rad) + err_y_global * np.cos(yaw_rad)
    return err_x_body, err_y_body


def compute_control_signals(
    pids: dict[str, PID],
    target_pos: np.ndarray,
    target_yaw_deg: float,
    current_pos: np.ndarray,
    previous_pos: np.ndarray,
    current_orien: np.ndarray,
    previous_orien: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Run all PID loops and return (thrust, roll_thrust, pitch_thrust, yaw_thrust).
    """
    current_yaw_deg = current_orien[2]
    previous_yaw_deg = previous_orien[2]

    dx = target_pos[0] - current_pos[0]
    dy = target_pos[1] - current_pos[1]
    facing_yaw_deg = np.degrees(np.arctan2(dy, dx)) + 180.0

    yaw_error      = (facing_yaw_deg - current_yaw_deg  + 180) % 360 - 180
    prev_yaw_error = (facing_yaw_deg - previous_yaw_deg + 180) % 360 - 180

    yaw_thrust = pids["yaw"].output_signal(0, [-yaw_error, -prev_yaw_error])

    thrust_correction = pids["pos_z"].output_signal(target_pos[2], [current_pos[2], previous_pos[2]])
    thrust = HOVER_THRUST + thrust_correction

    yaw_rad = np.radians(current_yaw_deg)
    err_x_curr, err_y_curr = global_error_to_body_frame(dx, dy, yaw_rad)
    err_x_prev, err_y_prev = global_error_to_body_frame(
        target_pos[0] - previous_pos[0],
        target_pos[1] - previous_pos[1],
        yaw_rad,
    )

    desired_pitch = pids["pos_x"].output_signal(0, [-err_x_curr, -err_x_prev])
    desired_roll  = -pids["pos_y"].output_signal(0, [-err_y_curr, -err_y_prev])

    dist_to_target = np.linalg.norm(current_pos - target_pos)
    pitch_factor = compute_pitch_factor(yaw_error, dist_to_target)
    desired_pitch *= pitch_factor

    roll_thrust  = -pids["roll"].output_signal(desired_roll,  [current_orien[0], previous_orien[0]])
    pitch_thrust = -pids["pitch"].output_signal(desired_pitch, [current_orien[1], previous_orien[1]])

    return thrust, roll_thrust, pitch_thrust, yaw_thrust


# --- Digital Twin ---

def get_geom_body_pos(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_name: str,
) -> np.ndarray:
    """Return the world position of the body that owns the named geom."""
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    body_id  = model.geom_bodyid[geom_id]
    return data.xpos[body_id].copy()


def compute_avoidance_target(
    start_pos: np.ndarray,
    target_pos: np.ndarray,
    obstacle_pos: np.ndarray,
) -> np.ndarray:
    """
    Compute a stable, corridor-relative bypass waypoint that steers the drone
    around an obstacle.

    Dynamically projects the obstacle onto the corridor's perpendicular vector
    to determine which side is clear and steers to that side.
    """
    flight_dir = target_pos - start_pos
    flight_len = np.linalg.norm(flight_dir)
    if flight_len < 1e-3:
        return target_pos

    flight_unit = flight_dir / flight_len
    perp = np.array([-flight_unit[1], flight_unit[0], 0.0])  # 90-deg left in XY
    perp_len = np.linalg.norm(perp)
    if perp_len > 1e-3:
        perp = perp / perp_len

    # Determine which side of the nominal corridor the obstacle is on
    vec_start_to_obs = obstacle_pos - start_pos
    lateral_offset = np.dot(vec_start_to_obs, perp)

    # Steer to the opposite side of the obstacle
    avoidance_dir = -perp if lateral_offset >= 0 else perp

    # Project the obstacle onto the nominal path
    proj_along = np.dot(obstacle_pos - start_pos, flight_unit)
    proj_along = np.clip(proj_along, 0.0, flight_len)         # stay between start and gate

    bypass = start_pos + proj_along * flight_unit + avoidance_dir * AVOIDANCE_OFFSET
    bypass[2] = target_pos[2]
    return bypass


def build_twin_model(world_xml: str) -> mujoco.MjModel:
    """
    Create an imperfect copy of the real world model for the digital twin.

    The twin is loaded from the same XML, but its physical parameters are
    intentionally perturbed to simulate incomplete knowledge of the real system.
    """
    twin_model = mujoco.MjModel.from_xml_string(world_xml)
    drone_body_id = mujoco.mj_name2id(twin_model, mujoco.mjtObj.mjOBJ_BODY, "x2")
    
    mass_factor = 1.0  # np.random.uniform(0.85, 1.15)
    twin_model.body_mass[drone_body_id] *= mass_factor
    
    inertia_factor = 1.0  # np.random.uniform(0.85, 1.15, size=3)
    twin_model.body_inertia[drone_body_id] *= inertia_factor
    
    print(f"[Twin perturbations] Mass scale = {mass_factor:.4f}")
    return twin_model


def sync_twin(
    real_data: mujoco.MjData,
    twin_data: mujoco.MjData,
    twin_model: mujoco.MjModel,
    pos_noise_std: float = 0.02,
    orien_noise_std: float = 0.01,
    vel_noise_std: float = 0.01,
) -> None:
    """
    Copy kinematic state from the real simulator into the twin, adding sensor noise.

    Only qpos and qvel are copied — the twin's own model parameters (mass, inertia)
    remain different from the real model, which is the source of prediction error.
    """
    # Copy controls directly
    twin_data.ctrl[:] = real_data.ctrl[:]

    # Copy qpos (position + quaternion) with random noise
    # Translation (x, y, z)
    twin_data.qpos[0:3] = real_data.qpos[0:3] + np.random.normal(0, pos_noise_std, 3)
    
    # Rotation Quaternion (w, x, y, z) with random noise
    quat = real_data.qpos[3:7] + np.random.normal(0, orien_noise_std, 4)
    twin_data.qpos[3:7] = quat / np.linalg.norm(quat)

    # Copy qvel (linear velocity + angular velocity) with random noise 
    twin_data.qvel[0:6] = real_data.qvel[0:6] + np.random.normal(0, vel_noise_std, 6)

    mujoco.mj_forward(twin_model, twin_data)


def is_drone_geom(name: str) -> bool:
    return any(part in name for part in ("rotor", "collision", "x2"))


def is_obstacle_geom(name: str) -> bool:
    return "obstacle" in name


def apply_thrust_to_data(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    thrust: float,
    roll_thrust: float,
    pitch_thrust: float,
    yaw_thrust: float,
) -> None:
    """Write PID outputs into actuator controls using the same mixing as DroneSimulator."""
    actuator_id = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    data.ctrl[actuator_id("thrust1")] = thrust + roll_thrust - pitch_thrust - yaw_thrust
    data.ctrl[actuator_id("thrust2")] = thrust - roll_thrust - pitch_thrust + yaw_thrust
    data.ctrl[actuator_id("thrust3")] = thrust - roll_thrust + pitch_thrust - yaw_thrust
    data.ctrl[actuator_id("thrust4")] = thrust + roll_thrust + pitch_thrust + yaw_thrust


def check_rollout_for_collision(
    twin_model: mujoco.MjModel,
    twin_data: mujoco.MjData,
    target_pos: np.ndarray,
    target_yaw: float,
    pids: dict[str, "PID"],
    max_steps: int = ROLLOUT_HORIZON_STEPS,
) -> tuple[bool, float, str, str]:
    """
    Advance the twin forward up to max_steps steps with active PID control.

    At every step the twin re-computes its own PID commands, so the predicted
    trajectory reflects how the autopilot would actually fly — not a frozen-thrust
    ballistic arc. PID state is cloned from the real controllers so integral
    accumulators start at the correct value without corrupting the real loop.

    Returns (collision_found, time_to_collision, geom1_name, geom2_name).
    """
    rollout_pids = {name: pid.clone() for name, pid in pids.items()}

    drone_body_id = mujoco.mj_name2id(twin_model, mujoco.mjtObj.mjOBJ_BODY, "x2")
    current_pos   = twin_data.xpos[drone_body_id].copy()
    current_orien = xquat_to_euler(twin_data.xquat[drone_body_id])
    initial_drone_pos = current_pos.copy()
    previous_pos   = current_pos.copy()
    previous_orien = current_orien.copy()

    for step_ahead in range(max_steps):
        thrust, roll_thrust, pitch_thrust, yaw_thrust = compute_control_signals(
            rollout_pids, target_pos, target_yaw,
            current_pos, previous_pos,
            current_orien, previous_orien,
        )
        apply_thrust_to_data(twin_model, twin_data, thrust, roll_thrust, pitch_thrust, yaw_thrust)
        mujoco.mj_step(twin_model, twin_data)

        for i in range(twin_data.ncon):
            contact = twin_data.contact[i]
            g1 = mujoco.mj_id2name(twin_model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or "unnamed"
            g2 = mujoco.mj_id2name(twin_model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or "unnamed"
            if is_drone_geom(g1) != is_drone_geom(g2) and "floor" not in g1 and "floor" not in g2:
                obstacle_geom = g2 if is_drone_geom(g1) else g1
                if is_obstacle_geom(obstacle_geom):
                    obstacle_pos = get_geom_body_pos(twin_model, twin_data, obstacle_geom)
                    if np.linalg.norm(initial_drone_pos - obstacle_pos) <= DETECTION_RADIUS:
                        return True, step_ahead * twin_model.opt.timestep, g1, g2

        previous_pos   = current_pos
        previous_orien = current_orien
        current_pos    = twin_data.xpos[drone_body_id].copy()
        current_orien  = xquat_to_euler(twin_data.xquat[drone_body_id])

    return False, 0.0, "", ""


# --- ML Adaptive Rollout ---

try:
    import torch
    import torch.nn as nn

    class RolloutMLP(nn.Module):
        """MLP that predicts rollout depth (collision_step) from drone state."""
        def __init__(self, input_dim: int, hidden_size: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, 1),
            )
        def forward(self, x):
            return self.net(x).squeeze(-1)

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def load_ml_model():
    """Load the trained MLP model and scaler from disk. Returns None if not found."""
    if not os.path.exists(ML_MODEL_PATH):
        print(f"[ML] Model file not found at {ML_MODEL_PATH}. Run execution/train_model.py first.")
        return None
    with open(ML_MODEL_PATH, 'rb') as f:
        payload = pickle.load(f)

    # Reconstruct the PyTorch model from state_dict
    if payload.get('torch_available', False) and TORCH_AVAILABLE:
        model = RolloutMLP(payload['input_dim'], payload['hidden_size'])
        model.load_state_dict(payload['model_state_dict'])
        model.eval()
        payload['model'] = model

    print(f"[ML] Model loaded. Val MAE = {payload['val_mae_steps']:.2f} steps.")
    return payload


def predict_needed_steps(payload, current_pos: np.ndarray, current_vel: np.ndarray, target_pos: np.ndarray) -> int:
    """
    Use the trained MLP to predict how many rollout steps are needed.

    Returns:
        >= ML_SKIP_THRESHOLD if no collision predicted (safe to skip rollout)
        N < ML_SKIP_THRESHOLD if collision predicted around step N
    """
    obs1 = np.array([-3.0, 0.0, 1.0])
    obs2 = np.array([-5.0, 0.0, 1.0])
    rel1 = obs1 - current_pos
    rel2 = obs2 - current_pos
    speed = float(np.linalg.norm(current_vel))

    features = np.array([[
        current_pos[0], current_pos[1], current_pos[2],
        current_vel[0], current_vel[1], current_vel[2], speed,
        rel1[0], rel1[1], rel1[2], float(np.linalg.norm(rel1)),
        rel2[0], rel2[1], rel2[2], float(np.linalg.norm(rel2)),
        float(np.linalg.norm(current_pos - target_pos)),
    ]], dtype=np.float32)

    features_scaled = payload['scaler'].transform(features)

    if payload.get('torch_available', False) and TORCH_AVAILABLE:
        model = payload['model']
        with torch.no_grad():
            pred_norm = float(model(torch.tensor(features_scaled, dtype=torch.float32)).item())
    else:
        pred_norm = float(payload['sklearn_model'].predict(features_scaled)[0])

    pred_steps = int(np.clip(pred_norm * ROLLOUT_HORIZON_STEPS, 0, ROLLOUT_HORIZON_STEPS))
    return pred_steps


def check_rollout_adaptive(
    twin_model: mujoco.MjModel,
    twin_data: mujoco.MjData,
    target_pos: np.ndarray,
    target_yaw: float,
    pids: dict,
    ml_payload: dict,
    current_pos: np.ndarray,
    current_vel: np.ndarray,
    ml_stats: dict,
    step_idx: int,
) -> tuple[bool, float, str, str]:
    """
    Adaptive rollout: the ML model predicts the needed number of steps.
    - If model says >= ML_SKIP_THRESHOLD steps -> skip rollout entirely.
    - Otherwise run only (predicted_step + ML_SAFETY_BUFFER) physics steps.
    Logs prediction info every 50 steps and accumulates stats into ml_stats.
    """
    predicted_step = predict_needed_steps(ml_payload, current_pos, current_vel, target_pos)

    if predicted_step >= ML_SKIP_THRESHOLD:
        ml_stats["skipped"] += 1
        ml_stats["steps_used"].append(0)
        if step_idx % 50 == 0:
            print(f"  [ML step {step_idx:>4}] pred={predicted_step:>3} steps  -> SKIP rollout (safe zone)")
        return False, 0.0, "", ""   # safe to skip

    horizon = min(predicted_step + ML_SAFETY_BUFFER, ROLLOUT_HORIZON_STEPS)
    ml_stats["ran"] += 1
    ml_stats["steps_used"].append(horizon)
    if step_idx % 50 == 0:
        print(f"  [ML step {step_idx:>4}] pred={predicted_step:>3} steps  -> ROLLOUT {horizon} steps "
              f"(saved {ROLLOUT_HORIZON_STEPS - horizon})")
    return check_rollout_for_collision(
        twin_model, twin_data, target_pos, target_yaw, pids, max_steps=horizon
    )


# --- Main simulation loop ---

def run_single_task(*, wind: bool, rotated_gates: bool, rendering_freq: float, fixed_track: bool, use_ml: bool = False) -> None:
    world = build_world(fixed_track, rotated_gates)

    model = mujoco.MjModel.from_xml_string(world)
    data  = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    twin_model = build_twin_model(world)
    twin_data  = mujoco.MjData(twin_model)

    ml_payload = load_ml_model() if use_ml else None
    if use_ml and ml_payload is None:
        print("[ML] Falling back to full physics rollout.")
        use_ml = False

    # Stats accumulator for ML logging (reset each run)
    ml_stats = {"skipped": 0, "ran": 0, "steps_used": []}

    view = viewer.launch_passive(model, data)
    view.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    view.cam.fixedcamid = model.camera("track").id

    pos_targets = [
        np.array([0.0, 0.0, 1.0]),
        data.body("red_gate").xpos.copy(),
        data.body("green_gate").xpos.copy(),
        data.body("blue_gate").xpos.copy(),
        np.array([-8.0, 0.0, 1.0]),
    ]
    yaw_quat_targets = [
        [1, 0, 0, 0],
        data.body("red_gate").xquat.copy().tolist(),
        data.body("green_gate").xquat.copy().tolist(),
        data.body("blue_gate").xquat.copy().tolist(),
        [1, 0, 0, 0],
    ]
    yaw_angle_targets = [xquat_to_euler(q)[2] for q in yaw_quat_targets]

    pids = build_pid_controllers(model.opt.timestep)

    data.qpos[0:3] = pos_targets[0]
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    wind_change_prob = 0.1 if wind else 0
    drone_sim = DroneSimulator(model, data, view, wind_change_prob=wind_change_prob, rendering_freq=rendering_freq)

    drone_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "x2")
    print(f"[Twin init] Real mass={model.body_mass[drone_body_id]:.4f} kg | "
          f"Twin mass={twin_model.body_mass[drone_body_id]:.4f} kg ")

    task_label = f"rotated={'yes' if rotated_gates else 'no'}, wind={'yes' if wind else 'no'}"
    print(f"Starting task ({task_label})")

    current_target_idx = 0

    try:
        for step_idx in range(SIM_TIME):
            current_pos, previous_pos     = drone_sim.position_sensor()
            current_orien, previous_orien = drone_sim.orientation_sensor()

            current_pos  = np.array(current_pos)
            previous_pos = np.array(previous_pos)

            if np.linalg.norm(current_pos - pos_targets[-1]) < WAYPOINT_REACH_DIST:
                break

            target_pos = pos_targets[current_target_idx]
            target_yaw = yaw_angle_targets[current_target_idx]

            if np.linalg.norm(current_pos - target_pos) < WAYPOINT_REACH_DIST:
                if current_target_idx < len(pos_targets) - 1:
                    current_target_idx += 1
                    target_pos = pos_targets[current_target_idx]
                    target_yaw = yaw_angle_targets[current_target_idx]

            # Twin predicts, real drone reacts
            sync_twin(data, twin_data, twin_model)
            if use_ml and ml_payload is not None:
                current_vel = data.qvel[0:3].copy()
                collision, t_ahead, g1, g2 = check_rollout_adaptive(
                    twin_model, twin_data, target_pos, target_yaw, pids,
                    ml_payload, current_pos, current_vel,
                    ml_stats, step_idx,
                )
            else:
                collision, t_ahead, g1, g2 = check_rollout_for_collision(
                    twin_model, twin_data, target_pos, target_yaw, pids
                )

            # Define nominal flight segment starting point
            start_pos = pos_targets[current_target_idx - 1] if current_target_idx > 0 else pos_targets[0]

            if collision:
                obstacle_geom        = g2 if is_drone_geom(g1) else g1
                obstacle_pos         = get_geom_body_pos(model, data, obstacle_geom)
                effective_target_pos = compute_avoidance_target(start_pos, target_pos, obstacle_pos)
                print(f"[ALARM] Collision in {t_ahead:.2f}s ({g1} vs {g2}). Bypassing via {effective_target_pos.round(2)}.")
            else:
                effective_target_pos = target_pos

            thrust, roll_thrust, pitch_thrust, yaw_thrust = compute_control_signals(
                pids, effective_target_pos, target_yaw,
                current_pos, previous_pos,
                current_orien, previous_orien,
            )

            drone_sim.sim_step(thrust, roll_thrust=roll_thrust, pitch_thrust=pitch_thrust, yaw_thrust=yaw_thrust)

        current_pos, _ = drone_sim.position_sensor()
        assert np.linalg.norm(np.array(current_pos) - pos_targets[-1]) < WAYPOINT_REACH_DIST, \
            "Drone did not reach the final target!"
        print(f"Task ({task_label}) completed successfully!")

        # --- ML summary ---
        if use_ml and ml_stats["steps_used"]:
            total_calls  = ml_stats["skipped"] + ml_stats["ran"]
            skipped      = ml_stats["skipped"]
            skip_rate    = 100.0 * skipped / total_calls if total_calls else 0
            steps_arr    = np.array(ml_stats["steps_used"])
            avg_horizon  = float(np.mean(steps_arr[steps_arr > 0])) if any(steps_arr > 0) else 0
            steps_saved  = skipped * ROLLOUT_HORIZON_STEPS + sum(
                ROLLOUT_HORIZON_STEPS - s for s in ml_stats["steps_used"] if s > 0
            )
            total_baseline = total_calls * ROLLOUT_HORIZON_STEPS
            savings_pct  = 100.0 * steps_saved / total_baseline if total_baseline else 0
            print(f"\n[ML Summary]")
            print(f"  Total rollout calls : {total_calls}")
            print(f"  Skipped entirely    : {skipped} ({skip_rate:.1f}%)")
            print(f"  Physics steps run   : {ml_stats['ran']}  (avg horizon: {avg_horizon:.1f} steps)")
            print(f"  Physics steps saved : {steps_saved} / {total_baseline} ({savings_pct:.1f}% reduction)")
    finally:
        try:
            view.close()
        except Exception:
            pass


def main(
    wind: bool = False,
    rotated_gates: bool = False,
    all_tasks: bool = False,
    runs: int = 10,
    rendering_freq: float = 3.0,
    fixed_track: bool = False,
    use_ml: bool = False,
) -> None:
    """Run digital twin simulation. Use --use-ml to enable ML-adaptive rollout."""
    if all_tasks:
        task_list = [(False, False), (True, False), (False, True), (True, True)]
    else:
        task_list = [(wind, rotated_gates)]

    for wind_flag, rotated in task_list:
        for run_idx in range(runs):
            print(f"\nRun {run_idx + 1}/{runs} for wind={wind_flag}, rotated_gates={rotated}")
            run_single_task(
                wind=wind_flag,
                rotated_gates=rotated,
                rendering_freq=rendering_freq,
                fixed_track=fixed_track,
                use_ml=use_ml,
            )


if __name__ == '__main__':
    tyro.cli(main)