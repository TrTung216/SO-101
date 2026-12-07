"""Real-robot 30 Hz ONNX inference loop for SO-101 using LeRobot SO101Follower."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from kinematics import Kinematics
from perception.aruco_pose import get_object_and_tray_in_base
from safety import limit_target, watchdog_ok

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HZ = 30
DT = 1.0 / HZ
ACT_SCALE = np.array([0.05] * 5 + [0.10], dtype=np.float32)
EMA = 0.5  # MUST match DeltaJointPositionActionCfg.ema_alpha in sim

_DEPLOY_DIR = Path(__file__).resolve().parent
cal = yaml.safe_load((_DEPLOY_DIR / "calib_map.yaml").read_text(encoding="utf-8"))
sign = np.array([cal[j]["sign"] for j in JOINTS], dtype=np.float32)
off = np.array([cal[j]["offset_rad"] for j in JOINTS], dtype=np.float32)
q_lo = np.array(cal["limits_lo"], dtype=np.float32) + 0.05
q_hi = np.array(cal["limits_hi"], dtype=np.float32) - 0.05


def real_to_sim(deg: np.ndarray) -> np.ndarray:
    return sign * np.deg2rad(deg) + off


def sim_to_real(rad: np.ndarray) -> np.ndarray:
    return np.rad2deg(sign * (rad - off))


def build_obs(
    q: np.ndarray,
    obj_pos_b: np.ndarray,
    tray_pos_b: np.ndarray,
    tcp_pos_b: np.ndarray,
    tcp_quat_b: np.ndarray,
    last_act: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """28D observation vector matching ObservationsCfg.PolicyCfg."""
    q_n = 2.0 * (q - lo) / (hi - lo) - 1.0
    return np.concatenate(
        [
            q_n,
            tcp_pos_b,
            tcp_quat_b,
            obj_pos_b,
            np.clip((obj_pos_b - tcp_pos_b) / 0.3, -3.0, 3.0),
            np.clip((tray_pos_b - obj_pos_b) / 0.3, -3.0, 3.0),
            last_act,
        ]
    ).astype(np.float32)[None]


def parse_args() -> argparse.Namespace:
    default_port = "COM3" if os.name == "nt" else "/dev/ttyACM0"
    p = argparse.ArgumentParser(description="Real-robot 30 Hz ONNX inference loop for SO-101.")
    p.add_argument("--port", type=str, default=default_port, help="Serial port (e.g. COM5 on Windows, /dev/ttyACM0 on Linux).")
    p.add_argument("--id", type=str, default="my_follower", help="LeRobot calibrated robot ID.")
    p.add_argument("--policy", type=str, default=str(_DEPLOY_DIR / "policy.onnx"), help="Path to exported policy.onnx.")
    p.add_argument("--max-rel-deg", type=float, default=5.0, help="Max per-step relative target in degrees (safety cap).")
    p.add_argument("--hz", type=float, default=float(HZ), help="Control loop frequency in Hz.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dt = 1.0 / args.hz

    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    from scipy.spatial.transform import Rotation

    kin = Kinematics()
    robot = SO101Follower(
        SO101FollowerConfig(
            port=args.port,
            id=args.id,
            use_degrees=True,
            max_relative_target=args.max_rel_deg,
        )
    )
    robot.connect()
    sess = ort.InferenceSession(args.policy, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    obs0 = robot.get_observation()
    q = real_to_sim(np.array([obs0[f"{j}.pos"] for j in JOINTS], dtype=np.float32))
    target = q.copy()
    filt = np.zeros(6, dtype=np.float32)
    last_act = np.zeros(6, dtype=np.float32)

    try:
        t_next = time.perf_counter()
        while True:
            t_loop = time.perf_counter()
            o = robot.get_observation()
            q = real_to_sim(np.array([o[f"{j}.pos"] for j in JOINTS], dtype=np.float32))

            obj_b, tray_b = get_object_and_tray_in_base()
            tcp_p, tcp_rot = kin.fk(q[:5])
            q_xyzw = Rotation.from_matrix(tcp_rot).as_quat()
            tcp_q = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)

            obs = build_obs(q, obj_b, tray_b, tcp_p, tcp_q, last_act, q_lo, q_hi)
            a = np.clip(sess.run(None, {in_name: obs})[0][0], -1.0, 1.0)

            filt = EMA * a + (1.0 - EMA) * filt
            target = np.clip(target + filt * ACT_SCALE, q_lo, q_hi)
            target[5] = np.clip(target[5], max(q_lo[5], q[5] - 0.12), min(q_hi[5], q[5] + 0.25))
            last_act = a

            target = limit_target(target, q, tcp_p)
            cmd = sim_to_real(target)
            robot.send_action({f"{j}.pos": float(cmd[i]) for i, j in enumerate(JOINTS)})

            if not watchdog_ok(time.perf_counter() - t_loop, dt):
                break
            t_next += dt
            time.sleep(max(0.0, t_next - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
