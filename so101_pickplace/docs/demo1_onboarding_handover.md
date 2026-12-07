# Tài liệu Onboarding & Kế hoạch Hoàn thành Demo 1 — Dự án ARM SO-101

**Dành cho:** Thành viên mới gia nhập nhóm (đã nắm PRD)  
**Mục tiêu Milestone hiện tại:** **Demo 1 (`Deadline: 2026-12-14`)** — *Isaac Sim Environment Setup + SO-101 Hardware Bring-up*  
**Thư mục làm việc chính:** `so101_pickplace/` *(độc lập hoàn toàn với các script thử nghiệm cũ)*

---

## 1. Nhóm đang ở đâu so với PRD Demo 1? (~80% Hoàn thành)

Trong 3 tiêu chí nghiệm thu (**Exit Criteria**) của Demo 1 trong PRD, toàn bộ phần **Mô phỏng Isaac Lab, Huấn luyện RL (PPO) và Xuất ONNX** đã hoàn thành vượt mục tiêu. Phần việc trọng tâm còn lại (~20%) là **đo đạc đối chiếu thực tế và kiểm chứng vòng lặp 30 Hz trên cánh tay SO-101 vật lý**.

| Tiêu chí nghiệm thu Demo 1 (theo PRD) | Trạng thái | Kết quả đã đạt / Việc còn lại |
| :--- | :---: | :--- |
| **1. Hội tụ RL Baseline gắp-đặt 1 vật trong Sim** | **Đã xong (100%)** | • Checkpoint tốt nhất `model_4300.pt` đạt **93.8% (30/32)** đặt êm chạm sàn khay + mở kẹp + rút tay gọn (`100%` vào khay, `0%` rơi vật, bật full Domain Randomization).<br>• Đã xuất [`deploy/policy.onnx`](../deploy/policy.onnx), sai số so với PyTorch `5.36e-07`, độ trễ chạy CPU **`0.026 ms`** (nhanh hơn yêu cầu `< 15 ms` của PRD ~580 lần). |
| **2. Đồng bộ tọa độ URDF/Sim với SO-101 thật** | **Đạt ~65%** | • Đã xoay hệ tọa độ Sim khớp mặt bàn thật (`+Y` hướng ra trước, `+X` sang phải) và viết sẵn bộ tính động học thuận [`deploy/kinematics.py`](../deploy/kinematics.py) + file cấu hình [`deploy/calib_map.yaml`](../deploy/calib_map.yaml).<br>• **Cần làm tiếp:** Đo thực tế kích thước vật/khay/vùng đặt trên bàn thật và hiệu chỉnh dấu `sign` + `offset_rad` của 6 khớp trên tay SO-101 thật. |
| **3. Vòng lặp đọc/ghi servo ổn định ở 30 Hz** | **Đạt ~50%** | • Đã viết xong runtime chạy thật [`deploy/so101_runner.py`](../deploy/so101_runner.py), khóa an toàn [`deploy/safety.py`](../deploy/safety.py) và công cụ test phần cứng [`deploy/test_hardware_30hz.py`](../deploy/test_hardware_30hz.py) (đã pass `--dry-run` ở `29.99 Hz`).<br>• **Cần làm tiếp:** Cắm cánh tay SO-101 thật qua USB-UART (`COMx`), đo benchmark 30 Hz và xuất file log nghiệm thu. |

---

## 2. Bản đồ Mã nguồn (`so101_pickplace/`) để nắm trong 5 phút

```text
so101_pickplace/
├── source/so101_lab/                       # Môi trường Isaac Lab RL
│   └── so101_lab/
│       ├── assets/so101.py                 # Cấu hình robot 6 khớp, xoay đế 180° Z
│       └── tasks/pick_place/
│           ├── pick_place_env_cfg.py       # Bàn, cube, khay, 28D/39D Obs, DR, Rewards
│           ├── agents/rsl_rl_ppo_cfg.py    # Siêu tham số RSL-RL PPO
│           └── mdp/
│               ├── actions.py              # Bộ lọc EMA 30 Hz + Anti-Windup kẹp
│               ├── rewards.py              # Hàm thưởng đơn điệu + khóa _placed_gently
│               ├── events.py               # Vùng spawn & Domain Randomization
│               ├── observations.py         # Vector quan sát 28D/39D theo hệ đế robot
│               └── terminations.py         # Điều kiện kết thúc thành công / rơi vật
├── scripts/                                # Script huấn luyện, xem GUI & xuất ONNX
│   ├── train.py                            # Train / Resume RSL-RL PPO
│   ├── play.py                             # Mở GUI Isaac Sim xem trực quan policy
│   ├── export_onnx.py                      # Xuất checkpoint .pt sang deploy/policy.onnx
│   └── sysid/step_response_sim.py          # Đáp ứng bước trong Sim phục vụ SysID
├── deploy/                                 # Chạy trên SO-101 thật (không cần Isaac Sim)
│   ├── test_hardware_30hz.py               # Công cụ test 30 Hz & kiểm tra góc Sim/Real
│   ├── calib_map.yaml                      # Bảng map chiều quay (sign) & góc 0 (offset_rad)
│   ├── kinematics.py                       # Động học thuận FK 5-DOF độc lập
│   ├── safety.py                           # Giới hạn vùng làm việc & sai số bám
│   ├── so101_runner.py                     # Vòng lặp suy luận ONNX 30 Hz trên tay thật
│   ├── policy.onnx                         # Model ONNX đã xuất (đạt 93.8% đặt êm)
│   └── perception/aruco_pose.py            # Nhận diện tọa độ vật/khay bằng ArUco
└── docs/                                   # Báo cáo tiến độ & tài liệu onboarding
```

### Lệnh chạy thử nhanh trên máy để hiểu hệ thống
```powershell
cd d:\SO-101\so101_pickplace

# 1. Xem robot gắp - đặt êm - rút tay trong mô phỏng Isaac Sim GUI (bản tốt nhất 93.8%):
d:\SO-101\.venv\Scripts\python.exe scripts/play.py --num_envs 4 --checkpoint logs/rsl_rl/so101_pick_place/2026-12-05_06-53-03/model_4300.pt

# 2. Chạy thử công cụ kiểm tra phần cứng 30 Hz ở chế độ giả lập (chưa cần cắm robot):
d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --dry-run --mode rw --osc-joint shoulder_pan --duration 2
```

---

## 3. Các công việc cụ thể cần làm tiếp để hoàn thành Demo 1

Đây là danh sách công việc thực địa (theo đúng thứ tự ưu tiên) để chốt trọn vẹn Demo 1 trước ngày **14/12/2026**:

### Bước 1: Đo đạc thực tế Bàn làm việc, Vật thể & Khay đích (Physical Measurement)
Policy hiện tại được train theo một bộ kích thước chuẩn. Cần lấy thước đo thực tế bộ kit thật của nhóm và điền vào bảng đối chiếu sau:

| Hạng mục đo | Giá trị đang dùng trong Sim | Ngưỡng sai lệch cho phép (không cần train lại) | Ghi chú cách đo thực tế |
| :--- | :--- | :--- | :--- |
| **Hệ trục bàn làm việc** | Gốc `(0, 0, 0)` tại tâm đáy đế SO-101; **`+Y` hướng thẳng ra trước mặt robot**, **`+X` hướng sang bên phải robot**, **`+Z` hướng lên trên** | Bắt buộc đặt đúng hướng trục | Dán băng keo đánh dấu gốc `(0,0)` và 2 trục `+X`, `+Y` trên mặt bàn. |
| **Vật thể (`Cube / Object`)** | Khối lập phương **`30 × 30 × 30 mm`**, nặng **`20 – 150 g`** | Rộng/Cao lệch **±3–5 mm** (`25–35 mm`), nặng trong `20–150 g` | Nếu rộng `< 20 mm` hoặc `> 40 mm`, hoặc cao `> 45 mm` → báo lại để fine-tune lại 20 phút từ `model_4300.pt`. |
| **Khay chứa (`Tray`)** | Lọt lòng **`100 × 100 mm`**, thành cao **`25 mm`**, đáy dày **`6 mm`** | Lọt lòng `≥ 95 mm`, thành cao **`≤ 25 mm`** | Nếu thành khay thật cao hơn `25 mm` (ví dụ `40 mm`), robot có thể quẹt thành khay khi đưa vật vào → cần cập nhật chiều cao thành khay trong Sim. |
| **Vùng đặt vật (`obj_spawn`)** | `x ∈ [12, 21] cm`, `y ∈ [1, 9] cm` | Đặt vật nằm gọn trong ô này | Vùng góc dưới bên phải gần đế robot. |
| **Vùng đặt khay (`Tray spawn`)** | Tâm khay tại `x ∈ [6, 16] cm`, `y ∈ [17.5, 23.5] cm` | Đặt tâm khay nằm gọn trong ô này | Vùng phía trước – bên phải, cách mép vùng đặt vật ít nhất `1.5 cm`. |
| **Độ dài đầu kẹp TCP** | Offset từ khung `gripper`: `(0.0071, 0.0, -0.090) m` | Lệch `< 8 mm` | Nếu lắp thêm đệm cao su dày hoặc đổi ngón kẹp in 3D dài khác chuẩn, cần đo lại khoảng cách từ tâm ốc khớp `gripper` tới điểm kẹp vật. |

---

### Bước 2: Kiểm tra An toàn Phần cứng (Operational Checklist — Bắt buộc trước khi cấp điện)

> [!CAUTION]
> Tuyệt đối kiểm tra nguồn trước khi cắm: cánh tay **Follower (SO-101)** dùng servo Feetech STS3215 áp **12V** (trong khi tay Leader nếu có thường dùng **5V**). Cắm nhầm nguồn 12V vào mạch 5V sẽ làm cháy mạch ngay lập tức.

1. **Nguồn điện & Cáp:** Kiểm tra chắc chắn adapter đúng áp/dòng (12V cho Follower), dây cáp nối chuỗi (daisy-chain) giữa 6 servo không bị căng khi vươn hết tầm.
2. **Giới hạn lực kẹp (Gripper Torque Cap):** Theo PRD, kiểm tra cấu hình giới hạn dòng/torque của servo số 6 (`gripper`) ở mức an toàn (**~10–15%** hoặc giới hạn dòng chống kẹt của STS3215) để không quá nhiệt khi bóp giữ vật cứng.
3. **Nút dừng khẩn cấp (E-Stop):** Luôn để sẵn tay ở công tắc nguồn 12V hoặc phím `Ctrl+C` trên terminal trong lần đầu chạy chế độ ghi (`--mode rw`). Dọn sạch vật cản trên mặt bàn.

---

### Bước 3: Kết nối USB-UART & Đồng bộ góc khớp Sim/Real (`calib_map.yaml`)

1. **Xác định cổng COM & Calibration gốc LeRobot:**
   - Cắm cáp USB điều khiển vào máy Windows, mở *Device Manager → Ports (COM & LPT)* xem cổng (ví dụ `COM5`).
   - Đảm bảo cánh tay đã chạy `lerobot-calibrate` cho ID `my_follower` (nếu nhóm đã có file calibration của LeRobot thì giữ nguyên ID đó).
2. **Chạy chế độ CHỈ ĐỌC (`--mode read` — an toàn 100%, servo thả lỏng hoặc giữ tay):**
   ```powershell
   cd d:\SO-101\so101_pickplace
   d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --port COM5 --id my_follower --mode read --duration 10
   ```
3. **Đối chiếu 6 khớp và tọa độ TCP với thực tế:**
   - Đặt tay robot ở tư thế chuẩn (hướng về vùng làm việc bên phải phía trước: `shoulder_pan ≈ +45°`, cánh tay nâng vừa phải, kẹp mở).
   - Nhìn bảng `=== Initial Pose & Sim/Real Coordinate Check ===` in trên terminal:
     - Kiểm tra từng khớp khi xoay nhẹ bằng tay: chiều tăng góc trong Sim có đúng chiều quy ước không? Nếu ngược dấu, đổi `sign: 1` thành `sign: -1` trong [`deploy/calib_map.yaml`](../deploy/calib_map.yaml).
     - Nếu vị trí góc 0 bị lệch cố định một góc $\Delta$, điền bù vào `offset_rad` trong [`deploy/calib_map.yaml`](../deploy/calib_map.yaml).
     - **Kiểm tra vàng (Golden Check):** Chấm đầu kẹp (TCP) nhẹ xuống 2–3 điểm đã biết tọa độ `(x, y, z)` trên mặt bàn (ví dụ `(0.15, 0.05, 0.02)` và `(0.11, 0.20, 0.02)`), chạy `--mode read` xem dòng `TCP (desk world frame)` in ra có khớp với thước đo thực tế (sai số `< 1 cm`) không!
4. **Kiểm tra lắc nhẹ từng khớp ±3° (`--mode rw --osc-joint`):**
   - Nhấc cánh tay lên giữa không trung (tránh chạm mặt bàn), chạy thử từng khớp một với biên độ nhỏ `3°`:
     ```powershell
     d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --port COM5 --id my_follower --mode rw --osc-joint shoulder_pan --osc-deg 3.0 --duration 6
     ```
   - Lần lượt kiểm tra `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` xem chuyển động êm và đúng chiều chưa.

---

### Bước 4: Đo Benchmark Vòng lặp 30 Hz & Chốt Nghiệm thu Demo 1

Khi Bước 3 đã khớp hoàn toàn, chạy lệnh đo vòng lặp đóng `30 Hz` liên tục trong 30 giây và xuất file bằng chứng JSON:

```powershell
d:\SO-101\.venv\Scripts\python.exe deploy/test_hardware_30hz.py --port COM5 --id my_follower --mode rw --duration 30 --log-out logs/demo1_hw_30hz.json
```

**Tiêu chí ĐẠT (Exit Criteria Demo 1 hoàn tất 100%):**
- Console in ra: **`DEMO1_LOOP_CHECK: PASS`**
- `achieved_hz` đạt **`>= 28.5 – 30.0 Hz`**
- `watchdog_trips == 0` (không có chu kỳ nào bị trễ quá `66.7 ms`)
- `work_p95_ms < 25 ms` (còn dư thời gian ngủ mỗi chu kỳ `33.3 ms`)
- Toàn bộ 6 khớp báo `[OK]` trong giới hạn và tọa độ `TCP (desk world frame)` khớp thước đo thực tế trên bàn `< 1 cm`.

---

## 4. Gợi ý Phân chia Công việc (Để chạy song song nhanh nhất)

- **Người phụ trách Phần cứng & Đo đạc (Thành viên mới có thể nhận chính ngay):**
  1. Đo thực tế kích thước Vật thể, Khay, và kẻ ô `obj_spawn` / `Tray spawn` trên bàn thật (Bước 1).
  2. Bring-up nguồn/USB cánh tay SO-101, hiệu chỉnh `deploy/calib_map.yaml` và lấy kết quả benchmark `demo1_hw_30hz.json` (Bước 2 → Bước 4).
- **Người phụ trách Mô phỏng & RL Policy:**
  1. Nhận bảng số đo thực tế từ Bước 1: nếu kích thước vật/khay thật có khác biệt đáng kể so với cube `30 mm` / khay `25 mm`, cập nhật config Sim và chạy fine-tune 20–30 phút từ `model_4300.pt` + xuất lại `policy.onnx`.
  2. Chuẩn bị dần môi trường xếp 3 vật tuần tự + tích hợp camera nhận diện tọa độ (`deploy/perception/aruco_pose.py`) cho **Demo 2 (`2026-12-28`)**.
