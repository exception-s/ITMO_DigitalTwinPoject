"""
collect_dataset.py
==================
Runs the digital twin simulation headless (no rendering) and collects one row
of data per main-loop step.

Features recorded (snapshot of real-drone state at sync time):
  pos_x, pos_y, pos_z          - position
  vel_x, vel_y, vel_z, speed   - velocity
  dx1, dy1, dz1, dist1         - relative to obstacle 1  (x=-3, y=0)
  dx2, dy2, dz2, dist2         - relative to obstacle 2  (x=-5, y=0)
  dist_target                  - Euclidean distance to current waypoint

Label:
  collision_step  - step (0-99) at which physics rollout found a collision,
                    or ROLLOUT_HORIZON_STEPS (100) if no collision was found.
"""

import sys
import os
import csv
import time

import numpy as np
import mujoco
import tyro
from scipy.spatial.transform import Rotation as R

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

# Fixed world positions of the two cylinders
OBS1_POS = np.array([-3.0, 0.0, 1.0])
OBS2_POS = np.array([-5.0, 0.0, 1.0])

SCENE_XML_PATH = os.path.join(
    os.path.dirname(__file__), '..', 'DigitalTwinProject', 'scene_with_obstacles.xml'
)
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '..', '.tmp', 'flight_dataset.csv')

CSV_HEADER = [
    "episode", "step",
    "pos_x", "pos_y", "pos_z",
    "vel_x", "vel_y", "vel_z", "speed",
    "dx1", "dy1", "dz1", "dist1",
    "dx2", "dy2", "dz2", "dist2",
    "dist_target",
    "collision_step",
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


def check_rollout_label(twin_model, twin_data, target_pos, target_yaw, pids):
    """Returns the rollout step (0-99) where collision was found, or 100 if none."""
    rpids  = {k: v.clone() for k, v in pids.items()}
    bid    = mujoco.mj_name2id(twin_model, mujoco.mjtObj.mjOBJ_BODY, "x2")
    cp     = twin_data.xpos[bid].copy()
    co     = xquat_to_euler(twin_data.xquat[bid])
    ip     = cp.copy()
    pp, po = cp.copy(), co.copy()

    for step in range(ROLLOUT_HORIZON_STEPS):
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
                        return step

        pp, po = cp, co
        cp = twin_data.xpos[bid].copy()
        co = xquat_to_euler(twin_data.xquat[bid])

    return ROLLOUT_HORIZON_STEPS


def build_twin_model(world_xml: str, scene_dir: str):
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


# Episode runner

def run_episode(episode_id: int, writer: csv.DictWriter) -> bool:
    scene_dir = os.path.dirname(SCENE_XML_PATH)
    old_cwd = os.getcwd()
    os.chdir(scene_dir)
    try:
        model = mujoco.MjModel.from_xml_path(os.path.basename(SCENE_XML_PATH))
    finally:
        os.chdir(old_cwd)
    data  = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    world_xml = open(SCENE_XML_PATH).read()
    twin_model = build_twin_model(world_xml, scene_dir)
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

    tidx    = 0
    cur_pos = np.array(data.body("x2").xpos.copy())
    prev_pos   = cur_pos.copy()
    prev_orien = xquat_to_euler(data.body("x2").xquat.copy())

    for step_id in range(SIM_TIME):
        cur_pos   = np.array(data.body("x2").xpos.copy())
        cur_orien = xquat_to_euler(data.body("x2").xquat.copy())
        cur_vel   = data.qvel[0:3].copy()

        if np.linalg.norm(cur_pos - pos_targets[-1]) < WAYPOINT_REACH_DIST:
            break

        target_pos = pos_targets[tidx]
        target_yaw = yaw_deg[tidx]
        if np.linalg.norm(cur_pos - target_pos) < WAYPOINT_REACH_DIST:
            if tidx < len(pos_targets) - 1:
                tidx += 1
                target_pos = pos_targets[tidx]
                target_yaw = yaw_deg[tidx]

        # Features
        rel1  = OBS1_POS - cur_pos
        dist1 = float(np.linalg.norm(rel1))
        rel2  = OBS2_POS - cur_pos
        dist2 = float(np.linalg.norm(rel2))
        dist_target = float(np.linalg.norm(cur_pos - target_pos))

        # Label from physics rollout
        sync_twin(data, twin_data, twin_model)
        collision_step = check_rollout_label(twin_model, twin_data, target_pos, target_yaw, pids)

        writer.writerow({
            "episode": episode_id, "step": step_id,
            "pos_x": round(float(cur_pos[0]), 4),
            "pos_y": round(float(cur_pos[1]), 4),
            "pos_z": round(float(cur_pos[2]), 4),
            "vel_x": round(float(cur_vel[0]), 4),
            "vel_y": round(float(cur_vel[1]), 4),
            "vel_z": round(float(cur_vel[2]), 4),
            "speed": round(float(np.linalg.norm(cur_vel)), 4),
            "dx1": round(float(rel1[0]), 4), "dy1": round(float(rel1[1]), 4), "dz1": round(float(rel1[2]), 4),
            "dist1": round(dist1, 4),
            "dx2": round(float(rel2[0]), 4), "dy2": round(float(rel2[1]), 4), "dz2": round(float(rel2[2]), 4),
            "dist2": round(dist2, 4),
            "dist_target": round(dist_target, 4),
            "collision_step": collision_step,
        })

        # Advance real simulation
        t, rt, pt, yt = compute_control_signals(
            pids, target_pos, target_yaw, cur_pos, prev_pos, cur_orien, prev_orien
        )
        apply_thrust(model, data, t, rt, pt, yt)
        mujoco.mj_step(model, data)

        prev_pos   = cur_pos
        prev_orien = cur_orien

    return bool(np.linalg.norm(cur_pos - pos_targets[-1]) < WAYPOINT_REACH_DIST)


# Entry point

def main(episodes: int = 300) -> None:
    """Collect flight dataset for adaptive rollout ML model."""
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    success_count = 0
    t0 = time.time()
    print(f"Collecting {episodes} episodes -> {OUTPUT_PATH}")

    with open(OUTPUT_PATH, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()

        for ep in range(episodes):
            success = run_episode(ep, writer)
            if success:
                success_count += 1
            elapsed = time.time() - t0
            eta = elapsed / (ep + 1) * (episodes - ep - 1)
            print(f"  ep {ep+1:>4}/{episodes}  ok={success}  "
                  f"rate={success_count}/{ep+1}  elapsed={elapsed:.0f}s  ETA={eta:.0f}s",
                  flush=True)

    print(f"\nDone. Success rate: {success_count}/{episodes} = {100*success_count/episodes:.1f}%")


if __name__ == '__main__':
    tyro.cli(main)
