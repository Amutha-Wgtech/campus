# Hotel / Hospitality Monitoring AI Inference with Face Blurring & YOLOv9

A production-ready computer vision pipeline for **hotel and hospitality** monitoring. All faces are automatically blurred before any analytics (GDPR/privacy compliance). YOLOv9 person detection with ByteTrack tracking powers 3 core hospitality use cases with real-time on-screen overlays, alerts, and annotated alert snapshots.

> **Previous retail use cases** (shoplifting, queue management, billing counter, occupancy) have been moved to the `old/` folder for archival.

---

## 🏨 Hospitality Monitoring Use Cases

### UC1 – Reception Counter (`data/hospitality/Reception .mp4`)
- **Detects**: Guests being served at desk, reception staff behind counter, standing queue length near desk, unserved walk-aways
- **Queue counting**: Only standing customers in the waiting area start a wait timer; seated customers are excluded from the queue and included in the total people count
- **Sofa Area**: **SKIPPED (Excluded)**: Lounge sofa seating area in foreground/left is ignored from queue metrics to prevent false alerts
- **Alerts**:
  - `Customer Waiting Unattended` (High) — standing guest waiting in queue `>= 10 seconds` without staff attending; seated customers do not trigger this alert
  - `Customer Left Without Service` (High) — guest waited in queue and departed without service
- **Output**: `outputs/hospitality_uc1_reception.mp4`

### UC2 – Restaurant (`data/hospitality/Restarunt.mp4`)
- **Detects**: Per-table occupancy using editable table ROIs, live table session duration, vacant vs occupied tables
- **Alerts**:
  - `Table Unattended` (High) — guests seated at table waiting without verified staff service for 15 seconds by default
- **Output**: `outputs/hospitality_uc2_restaurant.mp4`

To draw or adjust restaurant table ROIs (draw the seating area and exclude walkways):
```bash
python3 hospitality_inference.py --usecase 2 --input data/old/restarunt.mp4 --draw_restaurant_rois
```
Draw each table in the OpenCV window and press Enter/Space to save it; press `c` to keep that table's current ROI. The ROIs are saved beside the input as `restaurant_rois.json` and loaded automatically on later runs.

### UC3 – Corridor / Hallway (`data/hospitality/cooridor.mp4`)
- **Detects**: Live headcount of ALL people in camera view; peak headcount tracking
- **Alerts**:
  - `Corridor Crowded` (High) — headcount reaches or exceeds threshold
- **Output**: `outputs/hospitality_uc3_corridor.mp4`

---

## 📸 Alert Evidence Snapshots

All alerts save annotated JPEG snapshots to `alerts/` with face blurring applied:

| File Pattern | Use Case |
|---|---|
| `reception_guest_left_without_service_frame{N}_track{ID}.jpg` | UC1 – Guest left without being served |
| `reception_crowding_frame{N}.jpg` | UC1 – Reception waiting area crowded |
| `restaurant_{table}_long_session_frame{N}.jpg` | UC2 – Table long session alert |
| `restaurant_crowding_frame{N}.jpg` | UC2 – Restaurant room crowded |
| `corridor_crowding_frame{N}.jpg` | UC3 – Corridor crowded |

All incidents are logged in `alerts/alerts_summary.json`.

---

## 🔒 Privacy: Face Blurring

Every frame across all use cases is processed by `face_yolov8n.pt` before analysis — all faces receive adaptive Gaussian blur. No identifiable faces appear in any output video or alert snapshot.

---

## 🛠️ Installation

```bash
pip install -r requirements.txt
```

---

## 💻 How to Run

### Run All 3 Hospitality Use Cases:
```bash
python3 hospitality_inference.py --usecase all
```

### Run Individual Use Cases:
```bash
python3 hospitality_inference.py --usecase 1    # Reception Counter
python3 hospitality_inference.py --usecase 2    # Restaurant
python3 hospitality_inference.py --usecase 3    # Corridor
```

### Full Parameter Reference:
```bash
python3 hospitality_inference.py \
  --usecase all \
  --data_dir data \
  --output_dir outputs \
  --alerts_dir alerts \
  --desk_wait_seconds 10.0 \       # UC1: standing customer wait threshold (seconds)
  --draw_rois \                    # draw and save reception ROIs interactively
  --reception_crowd 8 \            # UC1: waiting area crowding threshold
  --sit_still_seconds 10.0 \       # UC2: stillness to count as seated (seconds)
  --long_session_minutes 0.25 \   # UC2: unattended-table alert delay (minutes; default 0.25 = 15s)
  --restaurant_crowd 15 \          # UC2: room crowding threshold
  --corridor_crowd 10              # UC3: corridor crowding threshold
```

---

## 📁 Output Files

| File | Description |
|------|-------------|
| `outputs/hospitality_uc1_reception.mp4` | Reception counter monitoring with desk/queue zones and guest tracking |
| `outputs/hospitality_uc2_restaurant.mp4` | Restaurant with per-table occupancy, session timers, crowding |
| `outputs/hospitality_uc3_corridor.mp4` | Corridor with live headcount and crowding alerts |
| `alerts/alerts_summary.json` | Structured JSON log of all alert events |
| `alerts/*.jpg` | Annotated alert snapshot frames (face-blurred) |

For full technical documentation, see [HOSPITALITY_DOCUMENTATION.md](HOSPITALITY_DOCUMENTATION.md).

---

## 📋 Retail Pipeline (Archived)

The original 4 retail use cases (shoplifting, queue management, billing counter, occupancy) are preserved in `old/` and can still be run via:
```bash
python3 retail_inference.py --usecase all
```

## Campus inference on the NVIDIA RTX 5060

Start in the project virtual environment with the dependencies above installed. Check
that `nvidia-smi` lists the RTX 5060, then replace the CPU PyTorch wheels with the
[CUDA 12.8 builds for Blackwell](https://pytorch.org/blog/pytorch-2-7/).

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda:0'))"
python campus_inference.py --usecase all
```

Campus defaults to `cuda:0` for both YOLO models. Use `--usecase 1`, `2`, `3`, or
`4` to run a single use case, and `--device cpu` to run on the CPU.
Reinstalling `requirements.txt` restores the CPU PyTorch wheels.

### Updated hostel scenario demo

UC4 defaults to the labeled demo for `data/campus/hostel_updated.mp4`.
Person boxes use YOLO tracking and shirt-color association. Character authorization,
entry/exit events, curfew violations, and smoking use the supplied scenario annotations.
The simulated clock is 22:30 within the 22:00–06:00 curfew.

```bash
python campus_inference.py --usecase 4 --hostel_mode demo
```

Entry and smoking events follow the supplied annotations. Smoking alerts
at 26 seconds after the annotated activity has lasted three seconds. Exit counts
require tracked feet beyond the gate sill for three consecutive frames. Evidence images
and `hostel_demo_report.json` save under `alerts/hostel_demo/`. The annotated output
video saves to `outputs/campus_uc4_hostel.mp4`.

For the revised 47.84-second clip, departure toward the gate does not trigger an
exit alert. The registered person's curfew-exit alert requires a confirmed crossing.
The actual alert total depends on whether that crossing is visible in the clip.

For the previous ROI-based monitoring path, pass `--hostel_mode live` and
`--hostel_video data/campus/hostel_old.mp4`. Add `--device cpu` when CUDA is unavailable.
