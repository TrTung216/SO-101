# Onboarding & Demo 1 Completion Guide — ARM SO-101 Project

**Audience:** New team member (already familiar with the PRD)  
**Active Milestone:** **Demo 1 (`Target Date: 2026-12-14`)** — *Isaac Sim Environment Setup + SO-101 Hardware Bring-up*  
**Active Workspace:** `so101_pickplace/` *(completely self-contained and independent of legacy scripts)*

---

## 1. Where We Stand Against PRD Demo 1 (~80% Complete)

Across the three **Exit Criteria** defined for Demo 1 in the PRD, the entire **Isaac Lab Simulation, RSL-RL PPO Training, and ONNX Export** stack is 100% complete and verified. The remaining ~20% focuses on **physical workspace/object measurements, Sim-to-Real joint calibration, and benchmarking the 30 Hz servo loop on the physical SO-101 arm**.

| Demo 1 Exit Criterion (PRD) | Status | Completed Work & Remaining Tasks |
| :--- | :---: | :--- |
| **1. RL Baseline Convergence (Single-Object Pick-and-Place in Sim)** | **100% Done** | • Peak checkpoint `model_4300.pt` reaches **93.8% (30/32)** deterministic gentle touch-down + release + retreat (`100%` in-tray, `0%` drops, full Domain Randomization enabled).<br>• Exported to [`deploy/policy.onnx`](../deploy/policy.onnx) with `5.36e-07` PyTorch–ONNX max error and **`0.026 ms` mean CPU inference latency** (~580× faster than the `< 15 ms` PRD budget). |
| **2. Synchronize URDF/Sim Coordinates with Physical SO-101** | **~65% Done** | • Sim robot base aligned to the physical desk frame (`+Y` forward, `+X` right); standalone FK in [`deploy/kinematics.py`](../deploy/kinematics.py) and joint mapping in [`deploy/calib_map.yaml`](../deploy/calib_map.yaml) implemented.<br>• **Remaining:** Measure physical object/tray/desk layout and verify 6-joint `sign` and `offset_rad` on the physical SO-101 arm. |
| **3. Stable 30 Hz Read/Write Servo Loop** | **~50% Done** | • Real-robot runtime [`deploy/so101_runner.py`](../deploy/so101_runner.py), safety clamps [`deploy/safety.py`](../deploy/safety.py), and hardware test utility [`deploy/test_hardware_30hz.py`](../deploy/test_hardware_30hz.py) ready (passed `--dry-run` at `29.99 Hz`).<br>• **Remaining:** Connect physical SO-101 over USB-UART (`COMx`), run the 30 s closed-loop benchmark, and save the verification log. |

---

## 2. 5-Minute Codebase Map (`so101_pickplace/`)

```text
so101_pickplace/
├── source/so101_lab/                       # Isaac Lab RL environment
│   └── so101_lab/
│       ├── assets/so101.py                 # 6-DOF robot config, 180° Z base alignment
│       └── tasks/pick_place/
│           ├── pick_place_env_cfg.py       # Scene, 28D/39D Obs, DR, Rewards
│           ├── agents/rsl_rl_ppo_cfg.py    # RSL-RL PPO hyperparameters
│           └── mdp/
│               ├── actions.py              # 30 Hz EMA + Gripper Anti-Windup
│               ├── rewards.py              # Monotonic rewards + _placed_gently latch
│               ├── events.py               # Spawn zones & Domain Randomization
│               ├── observations.py         # Base-frame 28D/39D state builders
│               └── terminations.py         # Success & drop terminations
├── scripts/                                # Training, Play & Export utilities
│   ├── train.py                            # Train / resume RSL-RL PPO
│   ├── play.py                             # Visualize trained policy in Isaac Sim GUI
│   ├── export_onnx.py                      # Export .pt checkpoint to deploy/policy.onnx
│   └── sysid/step_response_sim.py          # Sim step-response reference for SysID
├── deploy/                                 # Physical SO-101 runtime (no Isaac Sim needed)
│   ├── test_hardware_30hz.py               # 30 Hz servo benchmark & Sim/Real coordinate check
│   ├── calib_map.yaml                      # Per-joint sign (+/-1) & offset_rad mapping
│   ├── kinematics.py                       # Standalone 5-DOF forward kinematics
│   ├── safety.py                           # Workspace & tracking-error guardrails
│   ├── so101_runner.py                     # 30 Hz closed-loop ONNX deployment runner
│   ├── policy.onnx                         # Exported 93.8% gentle-placement policy
│   └── perception/aruco_pose.py            # ArUco object/tray pose estimator
└── docs/                                   # Progress reports & onboarding guides
```

### Quickstart Commands (Run Locally to Get Familiar)
```powershell
cd d:\SO-101\so101_pickplace

# 1. Watch the 93.8% gentle pick-and-place policy in Isaac Sim GUI:
d:\SO-101\.venv\Scripts\python.exe scripts/play.py --num_envs 4 --checkpoint logs/rsl_rl/so101_pick_place/2026-12-05_06-53-03/model_4300.pt

# 2. Dry-run the 30 Hz hardware test script (no physical robot required):
d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --dry-run --mode rw --osc-joint shoulder_pan --duration 2
```

---

## 3. Step-by-Step Action Plan to Complete Demo 1

Below are the concrete tasks (in priority order) needed to close out 100% of Demo 1 before **2026-12-14**:

### Step 1: Measure the Physical Desk, Object & Target Tray
The current policy was trained against standard nominal dimensions. Measure the team's physical kit with a ruler/caliper and compare against the table below:

| Item to Measure | Current Simulation Value | Tolerance (No Retraining Needed) | Measurement Notes |
| :--- | :--- | :--- | :--- |
| **Desk Coordinate Axes** | Origin `(0, 0, 0)` at center of SO-101 base bottom; **`+Y` points straight forward**, **`+X` points right**, **`+Z` points up** | Must match axis orientation | Mark `(0, 0)` and the `+X` / `+Y` axes on the tabletop with tape. |
| **Target Object (`Cube`)** | **`30 × 30 × 30 mm`** cube, mass **`20 – 150 g`** | Width/height within **±3–5 mm** (`25–35 mm`), mass `20–150 g` | If width `< 20 mm` or `> 40 mm`, or height `> 45 mm`, report dimensions so we run a ~20 min fine-tune from `model_4300.pt`. |
| **Target Tray (`Tray`)** | **`100 × 100 mm`** inner opening, **`25 mm`** wall height, **`6 mm`** floor thickness | Opening `≥ 95 mm`, wall height **`≤ 25 mm`** | If physical tray walls exceed `25 mm` (e.g. `40 mm`), the arch trajectory (`z = 4.8 cm`) may clip the rim — update Sim wall height & fine-tune. |
| **Object Spawn Zone (`obj_spawn`)** | `x ∈ [12, 21] cm`, `y ∈ [1, 9] cm` | Place object inside this rectangle | Lower-right region near the robot base. |
| **Tray Placement Zone (`Tray spawn`)** | Tray center at `x ∈ [6, 16] cm`, `y ∈ [17.5, 23.5] cm` | Place tray center inside this rectangle | Front-right region, keeping `≥ 1.5 cm` gap from `obj_spawn`. |
| **Gripper TCP Offset** | Local offset from `gripper` link: `(0.0071, 0.0, -0.090) m` | Deviation `< 8 mm` | Re-measure from the `gripper` pivot screw to the finger grasp point if custom 3D-printed fingers or thick pads are installed. |

---

### Step 2: Hardware Safety Pre-Flight Check (PRD Operational Checklist)

> [!CAUTION]
> Always verify power adapter ratings before plugging in: the **SO-101 Follower** arm uses **12V** Feetech STS3215 servos (whereas a Leader arm, if present, typically uses **5V**). Plugging 12V into a 5V rail will permanently damage the board.

1. **Power & Cabling:** Confirm the 12V supply for the Follower arm and check that all 6 daisy-chained servo cables move freely without snagging at full reach.
2. **Gripper Torque / Overload Cap:** Per the PRD, verify that servo #6 (`gripper`) has its torque/overload limit capped safely (**~10–15%**) so clamping rigid objects cannot overheat the STS3215 motor.
3. **Emergency Stop Readiness:** Keep a hand on the 12V power switch or `Ctrl+C` during the first closed-loop (`--mode rw`) test, and clear obstacles from the workspace.

---

### Step 3: USB-UART Connection & Sim/Real Coordinate Sync (`calib_map.yaml`)

1. **Identify Serial Port & LeRobot Calibration:**
   - Plug in the USB-UART controller and check *Windows Device Manager → Ports (COM & LPT)* (e.g. `COM5`).
   - Confirm `lerobot-calibrate` has been completed for robot ID `my_follower` (or pass your calibrated `--id`).
2. **Run Read-Only Mode First (`--mode read` — 100% safe, zero motor commands):**
   ```powershell
   cd d:\SO-101\so101_pickplace
   d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --port COM5 --id my_follower --mode read --duration 10
   ```
3. **Verify All 6 Joint Signs, Offsets & FK Coordinates:**
   - Place the physical arm in the nominal home posture (`shoulder_pan ≈ +45°` toward the front-right workspace, arm slightly raised, gripper open).
   - Inspect `=== Initial Pose & Sim/Real Coordinate Check ===` printed in the terminal:
     - Move each joint gently by hand: if a joint's angle changes in the opposite direction of Sim convention, flip `sign: 1` to `sign: -1` in [`deploy/calib_map.yaml`](../deploy/calib_map.yaml).
     - If a joint has a constant zero-point offset $\Delta$, enter it in `offset_rad` in [`deploy/calib_map.yaml`](../deploy/calib_map.yaml).
     - **Golden FK Check:** Touch the gripper TCP lightly to 2–3 measured `(x, y, z)` points on the desk (e.g. `(0.15, 0.05, 0.02)` and `(0.11, 0.20, 0.02)`), run `--mode read`, and confirm `TCP (desk world frame)` matches ruler measurements within **`< 1 cm`**.
4. **Single-Joint Gentle Wiggle Verification (`--mode rw --osc-joint`):**
   - Hold the arm safely in mid-air away from the desk and test each joint individually with a small `±3°` sine wave:
     ```powershell
     d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --port COM5 --id my_follower --mode rw --osc-joint shoulder_pan --osc-deg 3.0 --duration 6
     ```
   - Repeat across `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper` to confirm smooth actuation and matching command polarity.

---

### Step 4: 30 Hz Closed-Loop Servo Benchmark & Demo 1 Sign-off

Once Step 3 is verified, run a 30-second closed-loop read/write benchmark at `30 Hz` and export the JSON evidence log:

```powershell
d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --port COM5 --id my_follower --mode rw --duration 30 --log-out logs/demo1_hw_30hz.json
```

**Pass Criteria (Completes 100% of Demo 1 Exit Criteria):**
- Console prints: **`DEMO1_LOOP_CHECK: PASS`**
- `achieved_hz` is **`>= 28.5 – 30.0 Hz`**
- `watchdog_trips == 0` (no loop cycle exceeds `66.7 ms`)
- `work_p95_ms < 25 ms` (healthy margin within the `33.3 ms` control period)
- All 6 joints report `[OK]` within limits and `TCP (desk world frame)` matches physical desk coordinates within `< 1 cm`.

---

## 4. Suggested Role Split (Parallel Execution)

- **Hardware & Calibration Lead (Ideal immediate ownership for new teammate):**
  1. Measure physical Object, Tray, and mark `obj_spawn` / `Tray spawn` zones on the desk (Step 1).
  2. Bring up SO-101 power/USB, populate `deploy/calib_map.yaml`, verify FK alignment, and record `demo1_hw_30hz.json` (Steps 2–4).
- **Simulation & RL Policy Lead:**
  1. Receive physical measurements from Step 1; if real object/tray dimensions differ noticeably from `30 mm` cube / `25 mm` wall, update Sim config, run a 20–30 min fine-tune from `model_4300.pt`, and re-export `deploy/policy.onnx`.
  2. Begin extending the environment to 3-object sequential sorting + camera pose integration (`deploy/perception/aruco_pose.py`) for **Demo 2 (`2026-12-28`)**.
