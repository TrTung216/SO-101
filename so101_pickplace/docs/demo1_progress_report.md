# ARM SO-101 — Demo 1 Progress & System Architecture Report

**Milestone:** Demo 1 (`Target Date: 2026-12-14`) — *Isaac Sim Environment Setup & SO-101 Hardware Bring-up*  
**Project Root:** `so101_pickplace/`  
**Overall Demo 1 Progress:** **~80% Complete** *(100% Simulation, RL Convergence & ONNX Export complete; Hardware verification scripts ready for physical plug-in test)*

---

## 1. Progress Against PRD Demo 1 Exit Criteria

| PRD Exit Criterion | Status | Verified Result & Deliverables |
| :--- | :---: | :--- |
| **1. RL Baseline Convergence (Single-Object Pick-and-Place in Sim)** | **100% Done** | Peak checkpoint `model_4300.pt` achieves **93.8% (30/32)** deterministic gentle pick-and-place success under full Domain Randomization (`100%` in-tray, `0%` drops, `3.58 s` mean execution time). |
| **2. Policy Export & Inference Latency (`< 15 ms`)** | **100% Done** | Exported to [`deploy/policy.onnx`](../deploy/policy.onnx) via [`scripts/export_onnx.py`](../scripts/export_onnx.py); PyTorch–ONNX max error is **`5.36e-07`**, CPU latency is **`0.026 ms` mean / `0.034 ms` p95 / `0.121 ms` max** (~580× faster than the `15 ms` budget). |
| **3. URDF / Sim Coordinate Sync with Physical SO-101** | **~65% Done** | Sim base aligned to physical desk layout (`+Y` forward, `+X` right) in [`so101.py`](../source/so101_lab/so101_lab/assets/so101.py); analytical FK in [`deploy/kinematics.py`](../deploy/kinematics.py) and mapping in [`deploy/calib_map.yaml`](../deploy/calib_map.yaml) ready. *Remaining: verify 6-joint `sign`/`offset_rad` on physical arm.* |
| **4. Stable 30 Hz Read/Write Servo Loop** | **~50% Done** | Windows-ready 30 Hz runtime [`deploy/so101_runner.py`](../deploy/so101_runner.py), guardrails [`deploy/safety.py`](../deploy/safety.py), and benchmark tool [`deploy/test_hardware_30hz.py`](../deploy/test_hardware_30hz.py) implemented and dry-run verified (`29.99 Hz`). *Remaining: run 10 s benchmark on physical Feetech STS3215 servos.* |

> [!TIP]
> All simulation training, reward shaping, workspace alignment, and ONNX deployment artifacts are self-contained inside `so101_pickplace/`.

---

## 2. Quantitative Evaluation Summary (`model_4300.pt`)

Evaluated deterministically across **32 randomized episodes** (`Isaac-SO101-PickPlace-Play-v0`, full Domain Randomization enabled):

- **Task Success Rate (Gentle Place + Release + Retreat > 4 cm):** **30 / 32 (93.8%)**
- **Cube Placed Inside Tray (`final_in_tray`):** **32 / 32 (100.0%)**
- **Gentle Touch-Down Verified (`placed_gently`):** **30 / 32 (93.8%)**
- **Object Dropped Rate:** **0 / 32 (0.0%)**
- **Placement Accuracy:** `mean_xy = 1.88 cm` (`dx = -7.1 mm`, `dy = +10.5 mm`), `mean_obj_z = 2.15 cm` *(resting flush on the `2.10 cm` tray floor surface)*
- **Post-Release Arm Clearance:** `mean_tcp_obj = 13.05 cm` (`0/32` still grasping — ready for multi-object sequential sorting in Demo 2)
- **Mean Episode Duration:** `107.4 steps` (**~3.58 s** at `30 Hz`)
- **Joint Limit Safety:** `0.0%` soft-limit hits on `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` (`1.1%` upper-margin brush on `shoulder_pan`)

---

## 3. How Demo 1 Works — System Architecture

```mermaid
flowchart LR
    subgraph SIM["Isaac Lab Simulation (120 Hz PhysX / 30 Hz Control)"]
        DR["Domain Randomization (Mass, Friction, Gains, Delay)"] --> ENV["SO-101 Pick-and-Place Env"]
        ENV --> OBS["Asymmetric Obs (28D Actor / 39D Critic)"]
        OBS --> PPO["RSL-RL PPO Policy ([256, 128, 64] ELU)"]
        PPO --> ACT["EMA + Anti-Windup Delta Joint Action"]
        ACT --> ENV
        ENV --> REW["Monotonic Staged Reward + Gentle-Place Latch"]
        REW --> PPO
    end

    subgraph DEPLOY["Physical SO-101 Deployment (30 Hz Real-Time Loop)"]
        PPO -->|export_onnx.py| ONNX["policy.onnx (0.026 ms CPU)"]
        SERVO["Feetech STS3215 (LeRobot SO101Follower)"] -->|6 Joint Angles| CALIB["calib_map.yaml + FK (kinematics.py)"]
        PERC["Object & Tray Pose (aruco_pose.py)"] --> BUILD["28D State Builder"]
        CALIB --> BUILD
        BUILD --> ONNX
        ONNX --> SAFE["EMA + Anti-Windup + Safety Clamp (safety.py)"]
        SAFE -->|30 Hz Position Cmd| SERVO
    end
```

### 3.1 Workspace & Coordinate Frame Synchronization
- **Physical Desk Alignment ([`so101.py`](../source/so101_lab/so101_lab/assets/so101.py), [`events.py`](../source/so101_lab/so101_lab/tasks/pick_place/mdp/events.py)):** The SO-101 base is oriented (`rot = (0, 0, 0, 1)`, 180° about Z) so world **`+Y` points forward** and **`+X` points right**, matching the physical tabletop setup:
  - **Object Spawn (`obj_spawn`):** `x ∈ [0.12, 0.21] m`, `y ∈ [0.01, 0.09] m` (`30 mm` cube, random yaw `[-π, π]`).
  - **Tray Spawn (`Tray spawn`):** `x ∈ [0.06, 0.16] m`, `y ∈ [0.175, 0.235] m` (`100 × 100 mm` inner cavity, `25 mm` wall height, `6 mm` floor, random yaw `±15°`), guaranteeing a `≥ 1.5 cm` collision-free gap from object spawns and keeping `shoulder_pan` comfortably inside `[+0.35, +1.55] rad`.
- **Base-Frame Invariance ([`observations.py`](../source/so101_lab/so101_lab/tasks/pick_place/mdp/observations.py)):** All spatial observations (`tcp_pos`, `tcp_quat`, `obj_pos`, `tcp_to_obj`, `obj_to_tray`) are transformed into the robot's local base frame, matching the standalone analytical FK in [`deploy/kinematics.py`](../deploy/kinematics.py).

### 3.2 Asymmetric Actor–Critic Observation Design
Configured in [`pick_place_env_cfg.py`](../source/so101_lab/so101_lab/tasks/pick_place/pick_place_env_cfg.py) and [`rsl_rl_ppo_cfg.py`](../source/so101_lab/so101_lab/tasks/pick_place/agents/rsl_rl_ppo_cfg.py):
- **Actor (`28D`, deployable on real hardware without force sensors):**
  - Normalized joint angles `joint_pos` (`6D`, `[-1, 1]`, noise `±0.01`)
  - Base-frame `tcp_pos` (`3D`) and `tcp_quat` (`4D`)
  - Base-frame `obj_pos` (`3D`, noise `±5 mm`)
  - Scaled relative vectors `tcp_to_obj` (`3D`, `/ 0.3 m`) and `obj_to_tray` (`3D`, `/ 0.3 m`)
  - Previous raw action `last_action` (`6D`)
- **Critic (`39D`, simulation-only privileged inputs):**
  - Noise-free Actor features + `joint_vel` (`6D`), `obj_vel` (`3D`), and bilateral pad contact forces `finger_forces` (`2D` from `gripper_contact` and `jaw_contact` sensors) for accurate value estimation during PPO updates.

### 3.3 30 Hz Smoothed Control & Gripper Anti-Windup
Implemented identically in [`actions.py`](../source/so101_lab/so101_lab/tasks/pick_place/mdp/actions.py) (simulation) and [`deploy/so101_runner.py`](../deploy/so101_runner.py) (physical robot):
1. **EMA Action Smoothing:** `filt_t = 0.5 * a_t + 0.5 * filt_{t-1}` reduces high-frequency servo chatter.
2. **Cumulative Delta Target:** `target_t = clip(target_{t-1} + filt_t * scale, q_lo, q_hi)` with `scale = [0.05, 0.05, 0.05, 0.05, 0.05, 0.10] rad/step` (`1.5 rad/s` max arm speed at `30 Hz`).
3. **Gripper Integrator Anti-Windup:** Clamps `target[gripper] ∈ [q_grip - 0.12, q_grip + 0.25]`. When clamping a `30 mm` rigid object (`q_grip ≈ 0.26 rad`), this maintains full `1.0 Nm` PD holding torque without winding the hidden target down to `-0.17 rad`, enabling instant 1–2 step jaw release at the tray while protecting physical STS3215 gripper servos from stall overload.
4. **Latency & Dynamics Domain Randomization:** Randomizes `0–1` control-step action delay (`0–33 ms`), object mass (`20–150 g`), surface friction (`0.4–1.2`), actuator PD gains (`×0.7–1.3`), and joint friction/armature (`×0.5–2.0`).

### 3.4 Monotonic Staged Reward & Gentle-Placement Latch
Implemented in [`rewards.py`](../source/so101_lab/so101_lab/tasks/pick_place/mdp/rewards.py) so every phase transition strictly increases total return without reward cliffs or reward-hacking loopholes:
1. **Reach & Grasp (`reaching`, `grasp_closure`, `grasp_bonus`):** Guides TCP to the cube and rewards closing both jaws until bilateral pad contact (`> 0.05 N` on both `gripper` and `jaw`) is achieved.
2. **Off-Desk Lift Milestone (`lift`, `w = 15.0`):** Binary milestone requiring bilateral grasp while the cube is lifted `> 2.5 cm` above the table, eliminating table-dragging shortcuts.
3. **3D Arch Goal Tracking (`place_coarse w = 16.0`, `place_fine w = 8.0`, `lower_to_tray w = 6.0`):** Gated on held-off-desk status; smoothly interpolates target height from `z = 4.8 cm` outside the tray (clearing the `2.5 cm` tray walls) down to `z = 2.1 cm` on the tray floor at the tray center.
4. **Gentle-Placement Latch (`_placed_gently`):** Per-episode boolean latch that turns `True` **only** if the cube reaches within `1.2 cm` of the tray floor (`obj_z < 3.3 cm`, `d_xy < 4.2 cm`) **while still grasped**. Mid-air drops leave `_placed_gently = False` and earn zero downstream reward.
5. **Release, Vertical Retreat & Completion (`hold_in_tray w = -12.0`, `release_in_tray w = 15.0`, `retreat_in_tray w = 35.0`, `success w = 18000`):** Once `_placed_gently` latches, penalizes lingering with closed jaws, rewards jaw opening (`q_grip > 0.45 rad`), pulls TCP upward and `> 4 cm` clear of the resting cube, and awards a `+600` terminal bonus upon motionless placement (`vel < 0.05 m/s`), regularized by `action_rate = -0.15` and `joint_vel = -0.02`.

---

## 4. Remaining Steps to Close Out Demo 1 (Hardware Bring-up)

1. Connect the physical SO-101 USB–UART controller and run read-only coordinate verification:
   ```powershell
   cd d:\SO-101\so101_pickplace
   d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --port COM5 --mode read --duration 10
   ```
2. Verify joint signs/offsets in [`deploy/calib_map.yaml`](../deploy/calib_map.yaml) using `--mode rw --osc-joint <joint> --osc-deg 3.0`, then record the 30 Hz closed-loop benchmark log:
   ```powershell
   d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --port COM5 --mode rw --duration 10 --log-out logs/demo1_hw_30hz.json
   ```
