"""Demo 1 Hardware Bring-up Utility for physical SO-101 (30 Hz servo loop + Sim/Real coordinate sync).

Usage examples (from d:\\SO-101\\so101_pickplace):
  # 1) Safe read-only 30 Hz loop + live joint/FK coordinate readout:
  python deploy/test_hardware_30hz.py --port COM5 --mode read --duration 10

  # 2) Zero-motion read+write 30 Hz loop benchmark (writes current pose back):
  python deploy/test_hardware_30hz.py --port COM5 --mode rw --duration 10

  # 3) Gentle +/-3 deg single-joint sign verification (e.g. shoulder_pan):
  python deploy/test_hardware_30hz.py --port COM5 --mode rw --osc-joint shoulder_pan --osc-deg 3.0 --duration 6

  # 4) Offline dry-run (no hardware required):
  python deploy/test_hardware_30hz.py --dry-run --mode rw --duration 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import yaml

from kinematics import Kinematics
from safety import watchdog_ok

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
_DEPLOY_DIR = Path(__file__).resolve().parent


class _MockSO101:
    """Offline mock robot for dry-run testing without physical USB-UART hardware."""

    def __init__(self) -> None:
        self._pos = {f"{j}.pos": float(v) for j, v in zip(JOINTS, [45.8, -22.9, 45.8, 51.6, 0.0, 45.8])}

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def get_observation(self) -> dict[str, float]:
        time.sleep(0.002)
        return dict(self._pos)

    def send_action(self, action: dict[str, float]) -> None:
        time.sleep(0.002)
        for k, v in action.items():
            if k in self._pos:
                self._pos[k] = float(v)


def parse_args() -> argparse.Namespace:
    default_port = "COM3" if os.name == "nt" else "/dev/ttyACM0"
    p = argparse.ArgumentParser(description="SO-101 Demo 1 30 Hz servo loop & Sim/Real sync test.")
    p.add_argument("--port", type=str, default=default_port, help="Serial port (e.g. COM5 on Windows).")
    p.add_argument("--id", type=str, default="my_follower", help="LeRobot calibrated robot ID.")
    p.add_argument("--mode", choices=["read", "rw"], default="read", help="'read' (read-only) or 'rw' (read+write).")
    p.add_argument("--hz", type=float, default=30.0, help="Target loop frequency in Hz (default 30).")
    p.add_argument("--duration", type=float, default=10.0, help="Test duration in seconds.")
    p.add_argument("--max-rel-deg", type=float, default=5.0, help="Safety cap on per-step delta (deg).")
    p.add_argument("--osc-joint", type=str, default=None, choices=JOINTS, help="Optional single joint to wiggle in rw mode.")
    p.add_argument("--osc-deg", type=float, default=3.0, help="Wiggle amplitude in degrees (capped to <= 5 deg).")
    p.add_argument("--osc-freq", type=float, default=0.5, help="Wiggle sine frequency in Hz.")
    p.add_argument("--calib", type=str, default=str(_DEPLOY_DIR / "calib_map.yaml"), help="Path to calib_map.yaml.")
    p.add_argument("--log-out", type=str, default=None, help="Optional JSON path to save benchmark metrics.")
    p.add_argument("--dry-run", action="store_true", help="Run against a local mock robot without hardware.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dt = 1.0 / args.hz
    cal = yaml.safe_load(Path(args.calib).read_text(encoding="utf-8"))
    sign = np.array([cal[j]["sign"] for j in JOINTS], dtype=np.float64)
    off = np.array([cal[j]["offset_rad"] for j in JOINTS], dtype=np.float64)
    q_lo = np.array(cal["limits_lo"], dtype=np.float64)
    q_hi = np.array(cal["limits_hi"], dtype=np.float64)

    kin = Kinematics()

    if args.dry_run:
        robot = _MockSO101()
        print("[INFO] Running in --dry-run mode (mock SO-101).", flush=True)
    else:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

        print(f"[INFO] Connecting to SO101Follower on port={args.port}, id={args.id} ...", flush=True)
        robot = SO101Follower(
            SO101FollowerConfig(
                port=args.port,
                id=args.id,
                use_degrees=True,
                max_relative_target=args.max_rel_deg,
            )
        )

    robot.connect()
    try:
        obs0 = robot.get_observation()
        deg0 = np.array([obs0[f"{j}.pos"] for j in JOINTS], dtype=np.float64)
        q0 = sign * np.deg2rad(deg0) + off
        tcp_base, _ = kin.fk(q0[:5])
        # Desk frame in Isaac Sim has robot base rotated 180 deg around Z (+Y forward, +X right)
        tcp_desk = np.array([-tcp_base[0], -tcp_base[1], tcp_base[2]], dtype=np.float64)

        print("\n=== Initial Pose & Sim/Real Coordinate Check ===", flush=True)
        for i, j in enumerate(JOINTS):
            in_lim = "OK" if (q_lo[i] <= q0[i] <= q_hi[i]) else "OUT_OF_LIMIT!"
            print(
                f"  {j:14s}: real={deg0[i]:+7.2f} deg | sim={q0[i]:+6.3f} rad "
                f"(limits [{q_lo[i]:+.2f}, {q_hi[i]:+.2f}]) [{in_lim}]",
                flush=True,
            )
        print(f"  TCP (robot base frame): x={tcp_base[0]:+.4f} m, y={tcp_base[1]:+.4f} m, z={tcp_base[2]:+.4f} m", flush=True)
        print(f"  TCP (desk world frame): x={tcp_desk[0]:+.4f} m, y={tcp_desk[1]:+.4f} m, z={tcp_desk[2]:+.4f} m\n", flush=True)

        osc_idx = JOINTS.index(args.osc_joint) if args.osc_joint else None
        osc_amp = min(abs(args.osc_deg), 5.0)
        if args.mode == "rw" and osc_idx is not None:
            print(
                f"[INFO] Mode=rw with gentle wiggle on '{args.osc_joint}' (+/-{osc_amp:.1f} deg @ {args.osc_freq:.2f} Hz).",
                flush=True,
            )
        else:
            print(f"[INFO] Starting {args.hz:.1f} Hz loop (mode={args.mode}) for {args.duration:.1f} s ...", flush=True)

        n_steps = max(1, int(round(args.duration * args.hz)))
        work_ms: list[float] = []
        period_ms: list[float] = []
        watchdog_trips = 0

        t_start = time.perf_counter()
        t_next = t_start
        t_prev = t_start

        for step in range(n_steps):
            t0 = time.perf_counter()
            if step > 0:
                period_ms.append((t0 - t_prev) * 1000.0)
            t_prev = t0

            obs = robot.get_observation()
            deg = np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=np.float64)
            q_sim = sign * np.deg2rad(deg) + off
            _tcp, _ = kin.fk(q_sim[:5])

            if args.mode == "rw":
                cmd_deg = deg0.copy()
                if osc_idx is not None:
                    cmd_deg[osc_idx] += osc_amp * math.sin(2.0 * math.pi * args.osc_freq * (t0 - t_start))
                robot.send_action({f"{j}.pos": float(cmd_deg[i]) for i, j in enumerate(JOINTS)})

            loop_s = time.perf_counter() - t0
            work_ms.append(loop_s * 1000.0)
            if not watchdog_ok(loop_s, dt):
                watchdog_trips += 1

            t_next += dt
            sleep_s = t_next - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)

        total_s = time.perf_counter() - t_start
        achieved_hz = n_steps / total_s
        work_arr = np.array(work_ms, dtype=np.float64)
        per_arr = np.array(period_ms, dtype=np.float64) if period_ms else np.array([dt * 1000.0])
        overruns = int(np.sum(work_arr > dt * 1000.0))

        summary = {
            "mode": args.mode,
            "dry_run": args.dry_run,
            "port": args.port,
            "target_hz": args.hz,
            "achieved_hz": round(float(achieved_hz), 2),
            "steps": n_steps,
            "duration_s": round(float(total_s), 3),
            "work_mean_ms": round(float(work_arr.mean()), 3),
            "work_p95_ms": round(float(np.percentile(work_arr, 95)), 3),
            "work_max_ms": round(float(work_arr.max()), 3),
            "period_mean_ms": round(float(per_arr.mean()), 3),
            "period_std_ms": round(float(per_arr.std()), 3),
            "deadline_overruns": overruns,
            "watchdog_trips": watchdog_trips,
            "initial_tcp_desk_m": [round(float(v), 4) for v in tcp_desk],
        }

        print("=== 30 Hz Hardware Loop Summary ===", flush=True)
        for k, v in summary.items():
            print(f"  {k:20s}: {v}", flush=True)

        passed = (achieved_hz >= args.hz * 0.95) and (watchdog_trips == 0)
        print(f"\nDEMO1_LOOP_CHECK: {'PASS' if passed else 'FAIL'}", flush=True)

        if args.log_out:
            out_path = Path(args.log_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[INFO] Saved log to {out_path}", flush=True)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user (E-stop).", flush=True)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
