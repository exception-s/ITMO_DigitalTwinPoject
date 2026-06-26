"""
collect_ml_stats.py
===================
Runs one headless simulation episode with the ML adaptive rollout active
and records per-step statistics to .tmp/ml_stats.csv.

Then run:  python execution/plot_ml_stats.py
"""

import sys
import os
import csv
import time

import numpy as np
import mujoco
import tyro
from scipy.spatial.transform import Rotation as R
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'AutonomousDroneMujoco')))
from pid import PID


# Constants (must match main_twin.py)

SIM_TIME              = 5000
HOVER_THRUST          = 3.2496
WAYPOINT_REACH_DIST   = 0.2
ROLLOUT_HORIZON_STEPS = 100
YAW_DEAD_ZONE_DEG     = 45.0
YAW_PARTIAL_DEG       = 20.0
YAW_PARTIAL_FACTOR    = 0.4
BRAKE_DISTANCE        = 1.0
BRAKE_MIN_FACTOR      = 0.2
DETECTION_RADIUS      = 2.5
ML_SKIP_THRESHOLD     = 90
ML_SAFETY_BUFFER      = 15

OBS1_POS = np.array([-3.0, 0.0, 1.0])
OBS2_POS = np.array([-5.0, 0.0, 1.0])

SCENE_XML_PATH = os.path.join(
    os.path.dirname(__file__), '..', 'DigitalTwinProject', 'scene_with_obstacles.xml'
)
MODEL_PATH  = os.path.join(os.path.dirname(__file__), '..', '.tmp', 'rollout_model.pkl')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '..', '.tmp', 'ml_stats.csv')

CSV_HEADER = [
    "step", "pos_x", "pos_y", "pos_z",
    "dist1", "dist2", "dist_target",
    "predicted_step", "steps_used",
    "action",          # "SKIP" or "ROLLOUT"
    "collision_found",
    "waypoint_idx",
]


def xquat_to_euler(xquat):
    return R.from_quat([xquat[1], xquat[2], xquat[3], xquat[0]]).as_euler('xyz', degrees=True)


def build_pid_controllers(dt):
    return {
        "roll":  PID(5.0, 0.5, 1.0,  dt, (-1.0,  1.0)),
        "pitch": PID(5.0, 0.5, 0.3,  dt, (-1.0,  1.0)),
        "yaw":   PID(5.0, 0.0, 0.5,  dt, (-1.0,  1.0)),
        "pos_x": PID(6.0, 0.2, 15.0, dt, (-12.0, 12.0)),
        "pos_y": PID(4.0, 0.2, 10.0, dt, (-3.0,  3.0)),
        "pos_z": PID(6.0, 3.0, 3.0,  dt, (-3.0,  3.0)),
    }


def compute_pitch_factor(yaw_err_deg, dist):
    if abs(yaw_err_deg) > YAW_DEAD_ZONE_DEG:
        of = 0.0
    elif abs(yaw_err_deg) > YAW_PARTIAL_DEG:
        of = YAW_PARTIAL_FACTOR
    else:
        of = 1.0
    if dist < BRAKE_DISTANCE:
        bf = BRAKE_MIN_FACTOR + (1.0 - BRAKE_MIN_FACTOR) * dist
        return min(of, bf)
    return of


def body_frame(ex, ey, yaw_rad):
    return (
        ex * np.cos(yaw_rad) + ey * np.sin(yaw_rad),
        -ex * np.sin(yaw_rad) + ey * np.cos(yaw_rad),
    )


def compute_control_signals(pids, target_pos, target_yaw_deg, cp, pp, co, po):
    dx = target_pos[0] - cp[0]
    dy = target_pos[1] - cp[1]
    facing = np.degrees(np.arctan2(dy, dx)) + 180.0
    ye  = (facing - co[2] + 180) % 360 - 180
    pye = (facing - po[2] + 180) % 360 - 180
    yaw_t = pids["yaw"].output_signal(0, [-ye, -pye])
    thrust = HOVER_THRUST + pids["pos_z"].output_signal(target_pos[2], [cp[2], pp[2]])
    yr = np.radians(co[2])
    exc, eyc = body_frame(dx, dy, yr)
    exp, eyp = body_frame(target_pos[0]-pp[0], target_pos[1]-pp[1], yr)
    dp = pids["pos_x"].output_signal(0, [-exc, -exp])
    dr = -pids["pos_y"].output_signal(0, [-eyc, -eyp])
    dp *= compute_pitch_factor(ye, np.linalg.norm(cp - target_pos))
    roll_t  = -pids["roll"].output_signal(dr, [co[0], po[0]])
    pitch_t = -pids["pitch"].output_signal(dp, [co[1], po[1]])
    return thrust, roll_t, pitch_t, yaw_t


def apply_thrust(model, data, thrust, roll_t, pitch_t, yaw_t):
    aid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    data.ctrl[aid("thrust1")] = thrust + roll_t - pitch_t - yaw_t
    data.ctrl[aid("thrust2")] = thrust - roll_t - pitch_t + yaw_t
    data.ctrl[aid("thrust3")] = thrust - roll_t + pitch_t - yaw_t
    data.ctrl[aid("thrust4")] = thrust + roll_t + pitch_t + yaw_t


def is_drone_geom(name):
    return any(p in name for p in ("rotor", "collision", "x2"))


def is_obstacle_geom(name):
    return "obstacle" in name


def sync_twin(real_data, twin_data, twin_model, pn=0.02, on=0.01, vn=0.01):
    twin_data.ctrl[:] = real_data.ctrl[:]
    twin_data.qpos[0:3] = real_data.qpos[0:3] + np.random.normal(0, pn, 3)
    q = real_data.qpos[3:7] + np.random.normal(0, on, 4)
    twin_data.qpos[3:7] = q / np.linalg.norm(q)
    twin_data.qvel[0:6] = real_data.qvel[0:6] + np.random.normal(0, vn, 6)
    mujoco.mj_forward(twin_model, twin_data)


def check_rollout(twin_model, twin_data, target_pos, target_yaw, pids, max_steps):
    rpids = {k: v.clone() for k, v in pids.items()}
    bid   = mujoco.mj_name2id(twin_model, mujoco.mjtObj.mjOBJ_BODY, "x2")
    cp    = twin_data.xpos[bid].copy()
    co    = xquat_to_euler(twin_data.xquat[bid])
    ip    = cp.copy()
    pp, po = cp.copy(), co.copy()

    for step in range(max_steps):
        t, rt, pt, yt = compute_control_signals(rpids, target_pos, target_yaw, cp, pp, co, po)
        apply_thrust(twin_model, twin_data, t, rt, pt, yt)
        mujoco.mj_step(twin_model, twin_data)
        for i in range(twin_data.ncon):
            c  = twin_data.contact[i]
            g1 = mujoco.mj_id2name(twin_model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or "unnamed"
            g2 = mujoco.mj_id2name(twin_model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or "unnamed"
            if is_drone_geom(g1) != is_drone_geom(g2) and "floor" not in g1 and "floor" not in g2:
                obs = g2 if is_drone_geom(g1) else g1
                if is_obstacle_geom(obs):
                    obs_bid = twin_model.geom_bodyid[
                        mujoco.mj_name2id(twin_model, mujoco.mjtObj.mjOBJ_GEOM, obs)
                    ]
                    if np.linalg.norm(ip - twin_data.xpos[obs_bid]) <= DETECTION_RADIUS:
                        return True
        pp, po = cp, co
        cp = twin_data.xpos[bid].copy()
        co = xquat_to_euler(twin_data.xquat[bid])
    return False


def build_twin_model(world_xml, scene_dir):
    old_cwd = os.getcwd()
    os.chdir(scene_dir)
    try:
        m = mujoco.MjModel.from_xml_string(world_xml)
    finally:
        os.chdir(old_cwd)
    did = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "x2")
    m.body_mass[did]    *= np.random.uniform(0.85, 1.15)
    m.body_inertia[did] *= np.random.uniform(0.85, 1.15, size=3)
    return m


# ML inference (mirrors predict_needed_steps from main_twin.py)

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}\nRun execution/train_model.py first.")
    with open(MODEL_PATH, 'rb') as f:
        payload = pickle.load(f)

    if payload.get('torch_available', False):
        import torch
        import torch.nn as nn
        class RolloutMLP(nn.Module):
            def __init__(self, input_dim, hidden_size):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(input_dim, hidden_size), nn.ReLU(),
                    nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(),
                    nn.Linear(hidden_size // 2, 1),
                )
            def forward(self, x):
                return self.net(x).squeeze(-1)

        model = RolloutMLP(payload['input_dim'], payload['hidden_size'])
        model.load_state_dict(payload['model_state_dict'])
        model.eval()
        payload['model'] = model

    print(f"ML model loaded. Val MAE = {payload['val_mae_steps']:.2f} steps.")
    return payload


def predict_steps(payload, cur_pos, cur_vel, target_pos):
    rel1  = OBS1_POS - cur_pos
    rel2  = OBS2_POS - cur_pos
    speed = float(np.linalg.norm(cur_vel))
    features = np.array([[
        cur_pos[0], cur_pos[1], cur_pos[2],
        cur_vel[0], cur_vel[1], cur_vel[2], speed,
        rel1[0], rel1[1], rel1[2], float(np.linalg.norm(rel1)),
        rel2[0], rel2[1], rel2[2], float(np.linalg.norm(rel2)),
        float(np.linalg.norm(cur_pos - target_pos)),
    ]], dtype=np.float32)
    fs = payload['scaler'].transform(features)
    if payload.get('torch_available', False):
        import torch
        with torch.no_grad():
            pred_norm = float(payload['model'](torch.tensor(fs, dtype=torch.float32)).item())
    else:
        pred_norm = float(payload['sklearn_model'].predict(fs)[0])
    return int(np.clip(pred_norm * ROLLOUT_HORIZON_STEPS, 0, ROLLOUT_HORIZON_STEPS))


# Main run

def main() -> None:
    """Run one episode with ML adaptive rollout and save stats to .tmp/ml_stats.csv."""
    ml_payload = load_model()

    scene_dir = os.path.dirname(SCENE_XML_PATH)
    scene_xml = open(SCENE_XML_PATH).read()

    old_cwd = os.getcwd()
    os.chdir(scene_dir)
    try:
        model = mujoco.MjModel.from_xml_path(os.path.basename(SCENE_XML_PATH))
    finally:
        os.chdir(old_cwd)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    twin_model = build_twin_model(scene_xml, scene_dir)
    twin_data  = mujoco.MjData(twin_model)

    pos_targets = [
        np.array([0.0, 0.0, 1.0]),
        data.body("red_gate").xpos.copy(),
        data.body("green_gate").xpos.copy(),
        data.body("blue_gate").xpos.copy(),
        np.array([-8.0, 0.0, 1.0]),
    ]
    yaw_deg = [
        xquat_to_euler([1, 0, 0, 0])[2],
        xquat_to_euler(data.body("red_gate").xquat.copy())[2],
        xquat_to_euler(data.body("green_gate").xquat.copy())[2],
        xquat_to_euler(data.body("blue_gate").xquat.copy())[2],
        xquat_to_euler([1, 0, 0, 0])[2],
    ]

    pids = build_pid_controllers(model.opt.timestep)
    data.qpos[0:3] = pos_targets[0]
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qvel[:]   = 0
    mujoco.mj_forward(model, data)

    tidx     = 0
    prev_pos = np.array(data.body("x2").xpos.copy())
    prev_orien = xquat_to_euler(data.body("x2").xquat.copy())
    rows = []

    for step_id in range(SIM_TIME):
        cur_pos   = np.array(data.body("x2").xpos.copy())
        cur_orien = xquat_to_euler(data.body("x2").xquat.copy())
        cur_vel   = data.qvel[0:3].copy()

        if np.linalg.norm(cur_pos - pos_targets[-1]) < WAYPOINT_REACH_DIST:
            print(f"Reached final target at step {step_id}.")
            break

        target_pos = pos_targets[tidx]
        target_yaw = yaw_deg[tidx]
        if np.linalg.norm(cur_pos - target_pos) < WAYPOINT_REACH_DIST:
            if tidx < len(pos_targets) - 1:
                tidx += 1
                target_pos = pos_targets[tidx]
                target_yaw = yaw_deg[tidx]

        dist1       = float(np.linalg.norm(OBS1_POS - cur_pos))
        dist2       = float(np.linalg.norm(OBS2_POS - cur_pos))
        dist_target = float(np.linalg.norm(cur_pos - target_pos))

        # ML prediction
        sync_twin(data, twin_data, twin_model)
        predicted = predict_steps(ml_payload, cur_pos, cur_vel, target_pos)

        if predicted >= ML_SKIP_THRESHOLD:
            action        = "SKIP"
            steps_used    = 0
            collision_found = False
        else:
            horizon       = min(predicted + ML_SAFETY_BUFFER, ROLLOUT_HORIZON_STEPS)
            action        = "ROLLOUT"
            steps_used    = horizon
            collision_found = check_rollout(twin_model, twin_data, target_pos, target_yaw, pids, horizon)

        rows.append({
            "step": step_id,
            "pos_x": round(float(cur_pos[0]), 3),
            "pos_y": round(float(cur_pos[1]), 3),
            "pos_z": round(float(cur_pos[2]), 3),
            "dist1": round(dist1, 3),
            "dist2": round(dist2, 3),
            "dist_target": round(dist_target, 3),
            "predicted_step": predicted,
            "steps_used": steps_used,
            "action": action,
            "collision_found": int(collision_found),
            "waypoint_idx": tidx,
        })

        t, rt, pt, yt = compute_control_signals(
            pids, target_pos, target_yaw, cur_pos, prev_pos, cur_orien, prev_orien
        )
        apply_thrust(model, data, t, rt, pt, yt)
        mujoco.mj_step(model, data)
        prev_pos   = cur_pos
        prev_orien = cur_orien

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)

    total  = len(rows)
    skip   = sum(1 for r in rows if r["action"] == "SKIP")
    run    = sum(1 for r in rows if r["action"] == "ROLLOUT")
    saved  = skip * ROLLOUT_HORIZON_STEPS + sum(
        ROLLOUT_HORIZON_STEPS - r["steps_used"] for r in rows if r["action"] == "ROLLOUT"
    )
    baseline = total * ROLLOUT_HORIZON_STEPS
    print(f"\nDone. {total} steps recorded -> {OUTPUT_PATH}")
    print(f"  Skipped: {skip} ({100*skip/total:.1f}%)  |  Ran: {run}  |  Saved: {saved}/{baseline} ({100*saved/baseline:.1f}%)")


if __name__ == '__main__':
    main()
