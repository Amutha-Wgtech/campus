# Hospitality Monitoring AI Inference System — Technical Documentation

## 1. System Overview

This system extends the proven retail inference pipeline to **hotel and hospitality** monitoring. It processes CCTV footage with:

1. **Privacy-First Face Blurring**: Every frame is processed through `face_yolov8n.pt` before analytics; all faces are Gaussian-blurred to GDPR/data-privacy standard.
2. **YOLOv9 Person Detection & Tracking**: `yolov9c.pt` with ByteTrack delivers stable track IDs across frames.
3. **Three Hospitality Use Cases**:
   - **UC1 – Reception Counter**: Queue length, desk service count, guests who leave without service, area crowding.
   - **UC2 – Restaurant**: Per-table occupancy (10-second stillness), session duration, long-session alerts, room crowding.
   - **UC3 – Corridor/Hallway**: Live headcount with crowding threshold alerts.
4. **Alert Snapshots & JSON Log**: Every triggered alert saves an annotated JPEG to `alerts/` and appends a record to `alerts/alerts_summary.json`.

---

## 2. Directory & File Structure

```
Retail_inference/
├── hospitality_inference.py        # ← New: Unified hospitality pipeline
│
├── data/hospitality/               # Input CCTV videos
│   ├── Reception .mp4              # UC1 – CCTV hotel reception area (2614 frames, 87.1s @ 30fps)
│   ├── Restarunt.mp4               # UC2 – CCTV restaurant dining room (3223 frames, 107.4s @ 30fps)
│   └── cooridor.mp4                # UC3 – CCTV hotel corridor/hallway (785 frames, 26.2s @ 30fps)
│
├── outputs/                        # Processed output videos
│   ├── hospitality_uc1_reception.mp4
│   ├── hospitality_uc2_restaurant.mp4
│   └── hospitality_uc3_corridor.mp4
│
├── alerts/                         # Alert evidence (shared with retail alerts)
│   ├── alerts_summary.json         # Structured JSON event log (all alerts)
│   ├── reception_*.jpg             # UC1 alert snapshots
│   ├── restaurant_*.jpg            # UC2 alert snapshots
│   └── corridor_*.jpg              # UC3 alert snapshots
│
├── old/                            # Original retail output videos & alert images
│   ├── usecase1.mp4 ... usecase4.mp4
│   └── usecase*.jpg (alert frames)
│
├── face_blur.py                    # Face detection & Gaussian blur module
├── retail_inference.py             # Original retail pipeline (4 use cases)
├── engine/                         # Shared engine utilities
│   ├── alerts.py
│   ├── retail_common.py
│   ├── logging_setup.py
│   └── ...
├── face_yolov8n.pt                 # Face detection weights
├── yolov9c.pt                      # Person detection weights
└── yolov8n-pose.pt                 # Pose estimation weights
```

---

## 3. Use Case Details

### UC1 – Reception Counter (`data/hospitality/Reception .mp4`)

**Goal**: Monitor the hotel reception desk to measure service efficiency, track queue size, distinguish staff from guests, and detect unserved walk-aways. Specifically tailored to the overhead CCTV camera view with sofa lounge area exclusion.

| Metric | Description |
|--------|-------------|
| Total People | Live headcount of every detected person, including seated customers |
| Reception Staff | Hotel staff standing behind the reception desk counter (Gold badge & border, excluded from guest counters) |
| Guests at Desk | Count of guests at the reception desk counter being served (Cyan box) |
| Queue Near Desk | Count of standing guests waiting in line in front of the counter (Amber/Red box) |
| Guests Served | Cumulative count of unique guests who reached the desk |
| Left Unattended | Guests who waited in queue and departed without being served |
| Sofa Area | **SKIPPED (Excluded)**: Lounge sofa seating area in the foreground/left is ignored from queue metrics to prevent false alerts |

**Zone Design (Azure Grand reception camera)**:
- `Staff Area` (Gold): Receptionist position behind the counter on the right (`x: 0.65-0.75, y: 0.25-0.60`).
- `Reception Desk` (Cyan): Service position directly in front of the counter (`x: 0.40-0.68, y: 0.30-0.78`).
- `Queue Near Desk` (Orange): Standing waiting area shifted left of the service position (`x: 0.10-0.45, y: 0.22-0.92`).
- `[SKIPPED] Sofa Area` (Gray outline): Lounge seating at the far left (`x: 0.00-0.28, y: 0.12-0.78`), explicitly skipped from queue monitoring. Any detection whose bounding box overlaps this area is excluded before queue classification.

The fixed hotel logo/name panel on the right wall is strongly blurred in the reception output for privacy.

**Reception waiting rule**:
- Only standing customers in the waiting zone are added to the queue and given a wait timer.
- Seated customers do not start unattended alerts; they remain included in `Total People`.
- A standing customer triggers `Customer Waiting Unattended` after 10 seconds by default (`--desk_wait_seconds`).
- Sitting customers never start a queue timer and cannot trigger this alert.
- Run with `--draw_rois --reception_roi_file data/hospitality/reception_rois.json` to draw and save the four reception ROIs interactively.

**Staff vs Guest Detection**:
- Reception staff are stationed behind the front counter (`staff_zone`). Staff members are highlighted with a distinct Gold label `Staff #N [RECEPTION STAFF]`, separated in the HUD, and strictly excluded from guest queue and served statistics.

---

### UC2 – Restaurant (`data/hospitality/Restarunt.mp4`)

**Goal**: Track individual table occupancy, table session durations, long-session alerts, and room overcrowding across the dining room.

| Metric | Description |
|--------|-------------|
| Total Customers in Room | Live headcount of all customers visible (staff excluded) |
| Unique Customers in Room | Distinct customers detected in the current frame; excludes historical departed customers |
| Tables Occupied | Count of table ROIs containing at least one customer, including customers standing within the table area |
| Tables Vacant | Count of tables with no customers present |
| Session Duration | Time from customer arrival at table to table clearing |
| Table Unattended Alert | Alert when customers are at a table without staff service exceeding threshold |

**Table Zones (CCTV Dining Room)**:
Mapped to the dining tables in the room:
1. `Table 1 (Center Dining)`: Main central dining table with seated diners (`x: 0.58-0.82, y: 0.52-0.85`)
2. `Table 2 (Bottom Right)`: Dining table at bottom right (`x: 0.83-0.99, y: 0.68-1.00`)
3. `Table 3 (Window Right)`: Window dining table on the right (`x: 0.74-0.92, y: 0.34-0.54`)
4. `Table 4 (Window Center)`: Window dining table in the center (`x: 0.53-0.73, y: 0.34-0.54`)
5. `Table 5 (Foreground)`: Foreground dining table with place settings (`x: 0.62-0.85, y: 0.84-1.00`)
6. `Table 6 (Left Center)`: Long dining tables on the left section (`x: 0.14-0.44, y: 0.24-0.62`)
7. `Table 7 (Left Back)`: Back dining tables on the left section (`x: 0.18-0.44, y: 0.05-0.24`)
8. `Table 8 (Top Left)`: Small table at the very top of the camera view (`x: 0.01-0.14, y: 0.02-0.18`)
9. `Table 9 (Left Front)`: Front-left table (`x: 0.14-0.38, y: 0.52-0.78`)

**Occupancy Logic**:
- If 1 or more customers are at a table zone, the table is marked **OCCUPIED** (`Teal` zone fill) with live customer count and session timer.
- Proximity-based matching assigns each detected person to the single closest table, preventing double-counting between adjacent zones.
- Includes a persistence buffer so momentary detector drops do not reset table session timers (8 seconds by default; 2 seconds for legacy clip Table 2).
- Restaurant table ROIs can be redrawn with `--draw_restaurant_rois`; keep the ROI tight around the table seating area and exclude walkways to reduce pass-through false occupancy. Press `c` to retain an existing table ROI.
- Customer identities are deduplicated across ByteTrack ID changes using recent position and table association.
- Only a standing person with a white shirt and a verified dark vertical tie cue is classified as restaurant staff; a white-shirt customer without a tie remains a customer.
- The unattended-table alert waits 15 seconds by default. When verified staff reaches the table, the unattended alert is released while the table remains occupied.

**Alerts Raised**:
- `Table Unattended` (High severity) — when customers have waited without verified staff attendance for 15 seconds by default → `restaurant_{table_id}_unattended_table_frame{N}.jpg`
- `Restaurant Room Crowded` (Medium severity) → `restaurant_crowding_frame{N}.jpg`

**On-Frame Overlays**:
- `TEAL` filled box: Displayed **only when occupied** by customers, showing customer count and live session duration
- `RED` filled box: Occupied table exceeding the long-session duration threshold
- Empty / Vacant tables: **No bounding box drawn** (clean view of empty tables; vacant count is tracked in HUD)

---

### UC3 – Corridor / Hallway (`data/cooridor.mp4`)

**Goal**: Provide a continuous live headcount of all people in the corridor and monitor peak hallway occupancy without arbitrary crowd limits.

| Metric | Description |
|--------|-------------|
| Live Headcount | Real-time count of all persons detected in view |
| Peak This Session | Maximum headcount observed since session start |
| Status | Clear / Normal monitoring state |

**On-Frame Overlays**:
- Person bounding boxes: clean `GREEN` boxes with tracking IDs (`Person #ID`)
- Corridor boundary: subtle outline with `Corridor | People: N`
- HUD panel: live headcount, peak headcount, and status (no crowd limit line)

---

## 4. How to Run

### Run All 3 Use Cases:
```bash
python3 hospitality_inference.py --usecase all
```

### Run Individual Use Cases:
```bash
# UC1: Reception Counter -> outputs/hospitality_uc1_reception.mp4
python3 hospitality_inference.py --usecase 1

# UC2: Restaurant -> outputs/hospitality_uc2_restaurant.mp4
python3 hospitality_inference.py --usecase 2

# UC3: Corridor -> outputs/hospitality_uc3_corridor.mp4
python3 hospitality_inference.py --usecase 3
```

### Full Parameter Reference:
```bash
python3 hospitality_inference.py \
  --usecase all \
  --face_model face_yolov8n.pt \
  --person_model yolov9c.pt \
  --data_dir data \
  --output_dir outputs \
  --alerts_dir alerts \
  --desk_wait_seconds 15.0 \      # UC1: standing customer wait threshold in seconds
  --draw_rois \                    # draw and save reception ROIs interactively
  --reception_crowd 8 \           # UC1: waiting area count for crowding alert
  --sit_still_seconds 10.0 \      # UC2: stillness duration to count as seated
  --long_session_minutes 0.25 \  # UC2: unattended-table alert delay (minutes; default 0.25 = 15s)
  --restaurant_crowd 15 \         # UC2: total guests for room crowding alert
  --corridor_crowd 10             # UC3: headcount threshold for corridor crowding alert
```

---

## 5. Alert Schema (`alerts/alerts_summary.json`)

Each alert entry follows this schema:
```json
{
  "usecase": "uc1_reception_no_service",
  "frame_idx": 423,
  "timestamp_sec": 14.1,
  "alert_title": "Guest Left Without Service",
  "metadata": {
    "track_id": 7,
    "wait_seconds": 32.5,
    "severity": "High"
  },
  "snapshot_path": "/absolute/path/to/alerts/reception_guest_left_without_service_frame423_track7.jpg"
}
```

| Field | Description |
|-------|-------------|
| `usecase` | Identifier: `uc1_reception_no_service`, `uc1_reception_crowding`, `uc2_restaurant_long_session`, `uc2_restaurant_crowding`, `uc3_corridor_crowding` |
| `frame_idx` | Video frame number when the alert was captured |
| `timestamp_sec` | Elapsed seconds in the video |
| `alert_title` | Human-readable alert description |
| `metadata.severity` | `High` / `Medium` |
| `snapshot_path` | Absolute path to the saved annotated JPEG |

---

## 6. ROI Zone Defaults

All zones use normalised coordinates (0.0–1.0, relative to frame width/height).

### UC1 Reception Zones:
| Zone | x1 | y1 | x2 | y2 |
|------|----|----|----|----|
| Reception Desk | 0.20 | 0.10 | 0.80 | 0.45 |
| Guest Waiting Area | 0.05 | 0.45 | 0.95 | 0.95 |

### UC2 Restaurant Table Zones:
| Table | x1 | y1 | x2 | y2 |
|-------|----|----|----|-----|
| Table 1 | 0.04 | 0.10 | 0.28 | 0.45 |
| Table 2 | 0.36 | 0.10 | 0.64 | 0.45 |
| Table 3 | 0.72 | 0.10 | 0.96 | 0.45 |
| Table 4 | 0.04 | 0.55 | 0.28 | 0.92 |
| Table 5 | 0.36 | 0.55 | 0.64 | 0.92 |
| Table 6 | 0.72 | 0.55 | 0.96 | 0.92 |

### UC3 Corridor Zone:
| Zone | x1 | y1 | x2 | y2 |
|------|----|----|----|----|
| Main Corridor | 0.02 | 0.02 | 0.98 | 0.98 |

---

## 7. Model Weights

| File | Architecture | Task |
|------|-------------|------|
| `face_yolov8n.pt` | YOLOv8n-Face | Face detection & blurring (privacy) |
| `yolov9c.pt` | YOLOv9-Compact | Person detection & tracking |

*Note: Pose model (`yolov8n-pose.pt`) is used only by the retail pipeline (shoplifting detection), not in the hospitality pipeline.*
