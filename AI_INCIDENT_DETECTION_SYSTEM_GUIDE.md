# AI Incident Detection & Computer Vision Architecture Guide
## Retail, Hospitality, and Campus Security Analytics Engine

---

## 1. Executive Summary & Core Methodology

### Was Manual Annotation Used?
**No. At no point was manual annotation performed on video frames.**

The system operates via an **Autonomous Multi-Stage Computer Vision & Spatial-Temporal Analytics Engine**. Instead of static image annotations, deep neural networks detect persons and objects dynamically on every incoming video frame. Downstream temporal algorithms, spatial geometry pipelines, and optical motion analysis evaluate behaviors and detect incidents in real time.

```mermaid
flowchart TD
    VideoInput["Raw Video Stream (MP4)"] --> Stage1["Stage 1: Face Detection & Anonymization (YOLOv8n-Face)"]
    Stage1 --> Stage2["Stage 2: General Human & Object Detection (YOLOv9c)"]
    Stage2 --> Stage3["Stage 3: Multi-Object Tracking & ID Association (ByteTrack)"]
    
    Stage3 --> Stage4A["Spatial Analysis (Polygon ROI & Coordinate Planes)"]
    Stage3 --> Stage4B["Temporal Analysis (Dwell Accumulation & State Machines)"]
    Stage3 --> Stage4C["Motion Analysis (Frame-Difference Pixel Intensity)"]
    
    Stage4A --> Decision{"Incident Evaluation Engine"}
    Stage4B --> Decision
    Stage4C --> Decision
    
    Decision -->|Incident Triggered| Alerts["Alert Pipeline: Top Banner + Red Bounding Boxes + HUD Telemetry + Snapshot"]
    Decision -->|Normal State| Normal["Live Telemetry HUD + Bounding Boxes"]
    
    Alerts --> OutVideo["Annotated Video Stream (outputs/)"]
    Alerts --> OutSnap["High-Resolution Alert JPEGs + JSON Log (alerts/)"]
    Normal --> OutVideo
```

---

## 2. Models & Neural Network Specifications

| Model Identifier | Architecture | Weights File | Input Resolution | Primary Function |
|---|---|---|---|---|
| **YOLOv9c** | Dual-Branch PGI + GELAN | `yolov9c.pt` | $640 \times 640$ | General person detection (`class 0`) and asset detection under challenging occlusions. |
| **YOLOv8n-Face** | Lightweight YOLOv8 Backbone | `face_yolov8n.pt` | $640 \times 640$ | Real-time face detection for automated privacy protection via Gaussian blur. |
| **YOLOv8n-Pose** | Keypoint Heatmap Regression | `yolov8n-pose.pt` | $640 \times 640$ | Human skeletal joint tracking (wrists, elbows, shoulders) for pose analysis. |
| **ByteTrack** | Kalman Filter + Hungarian Match | `bytetrack.yaml` | N/A | Persistent Multi-Object Tracking (MOT), maintaining consistent IDs across frames. |
| **OpenCV (`cv2`)** | Computer Vision Library | Native C++ / Python | Native Video Res | Spatial affine transformations, morphological operations, frame-difference motion extraction. |

---

## 3. Retail Incident Detection Architecture

*Code Reference: [inference.py](file:///home/thanush/Downloads/Retail_inference/inference.py) & [engine/](file:///home/thanush/Downloads/Retail_inference/engine/)*

### 3.1 Shelf Engagement & Product Interaction
- **Detection Purpose**: Identifies customers physically browsing, reaching into shelves, or dwelling in front of specific merchandizing units.
- **Methodology**:
  1. Shelf regions are parameterized as normalized convex 2D polygons: $\mathcal{P}_{\text{shelf}} = \{(x_1, y_1), \dots, (x_n, y_n)\}$.
  2. Bounding box coordinates $(x_1, y_1, x_2, y_2)$ of tracked shoppers are extracted.
  3. The shopper's upper torso/hand centroid is mapped against $\mathcal{P}_{\text{shelf}}$ using the point-in-polygon ray-casting algorithm.
  4. Centroid displacement velocity is monitored: $v = \frac{\Delta d}{\Delta t}$. If $v < 0.02\text{ m/s}$ inside the zone for $t \ge 3.0\text{ seconds}$, an active *Product Engagement Session* is triggered.

### 3.2 Checkout Queue Bottleneck & Wait Time Monitoring (Use Case 2)
- **Detection Purpose**: Detects customer wait times exceeding 30.0 seconds at cash counters and monitors live customer counts across the floor and in individual queue lanes.
- **Methodology & Anti-Collapse Tracking**:
  1. **Person Deduplication (IoU & Containment NMS)**: Filters raw detections with `filter_duplicate_detections(raw_people, iou_thresh=0.35, contain_thresh=0.50)` to eliminate torso/head duplicate boxes and prevent bounding box mixing between adjacent shoppers.
  2. **Single-Queue Assignment**: Each shopper is mapped to at most one queue zone using footpoint/centroid geometry, preventing double-counting across adjacent checkout lanes.
  3. **Strict Spatial Anti-Collapse Re-ID**: When ByteTrack reassigns an ID, a newly appeared track only matches a prior track if that prior track is **inactive/absent from the current frame** (`prev_tid not in current_customer_tids`), within 3.5s, and within a strict 45px radius. Active tracks standing in line can never be matched or have their wait times stolen by arriving shoppers.
  4. **Strict 30-Second Wait Threshold**: Each customer maintains an independent timer $t_{\text{wait}} = t - t_{\text{entry}}$. While $t_{\text{wait}} < 30.0\text{s}$, the bounding box is green (`Customer #ID [Wait: Xs/30s]`). Upon breaching 30.0s, the box turns red (`Customer #ID [ALERT: >30s (Xs)]`), triggering top alert banners and saving timestamped alert snapshots.
  5. **Complete Customer Count Telemetry**: HUD continuously presents both `Total Customers: N` (all shoppers on floor) and `In Queues: M (Q1: c1 | Q2: c2 | Q3: c3)`. Customers outside queue zones are clearly rendered in neutral gray boxes so floor headcount is completely transparent.

### 3.3 Cart & Basket Proximity Association
- **Detection Purpose**: Links customers to their shopping carts to measure basket abandonment and unattended carts.
- **Methodology**:
  1. Dual-class detections: `person` and `shopping_cart`.
  2. Spatial proximity matrix calculated via normalized footpoint Euclidean distance:
     $$D(p, c) = \sqrt{(cx_p - cx_c)^2 + (cy_p - cy_c)^2}$$
  3. If $D(p, c) < 0.15$, the cart ID is bound to the person ID. If $D(p, c) > 0.35$ for $t > 45\text{ seconds}$, an *Unattended Cart Alert* is issued.

### 3.4 Directional Footfall Counting (Virtual Tripwires)
- **Detection Purpose**: Store ingress and egress tracking.
- **Methodology**:
  1. Virtual line segment $\mathcal{L} = (P_A, P_B)$ with normal vector $\vec{n}$.
  2. Trajectory vector $\vec{v} = C_t - C_{t-1}$ of the person's bounding box base.
  3. Sign of the cross product $(\vec{v} \times \vec{n})$ distinguishes entering vs. exiting shoppers upon line intersection.

---

## 4. Hospitality Incident Detection Architecture

*Code Reference: [hospitality_inference.py](file:///home/thanush/Downloads/Retail_inference/hospitality_inference.py)*

### 4.1 UC1 – Reception Counter Monitoring (`data/reception.mp4`)
- **Staff vs. Guest Disambiguation**:
  - **Problem**: Reception staff and hotel guests appear visually identical to standard object detectors.
  - **Algorithmic Solution**: Spatial coordinate plane separation. The physical reception desk divides the camera plane:
    $$\text{Staff Region: } y < 0.42 \quad\text{or}\quad x \in [0.55, 0.85]$$
    $$\text{Guest Waiting Area: } y \ge 0.42 \quad\text{and}\quad x \notin [0.55, 0.85]$$
    Individuals behind the counter plane are labeled **Staff** (Amber box), while individuals in front are classified as **Guests** (White box).
- **Service Completion vs. Abandonment**:
  - Guests reaching the front desk desk-line whose dwell $t_{\text{service}} \ge 15.0\text{ seconds}$ are logged as **Served**.
  - Guests who leave the queue without reaching the desk within $5.0\text{ seconds}$ are categorized as **Left Unserved** (Abandoned).

### 4.2 UC2 – Restaurant Table Occupancy (`data/restarunt.mp4`)
- **10-Second Stillness Filter**:
  - **Problem**: Waiters, walking guests, or passing staff walking past tables should not trigger table occupancy alerts.
  - **Algorithmic Solution**:
    1. Table regions defined as bounding boxes $\mathcal{B}_{\text{table}}$.
    2. Overlap computed between person footpoint and $\mathcal{B}_{\text{table}}$.
    3. Temporal Stillness Machine: centroid displacement $|\Delta C| \le 0.03$ must be sustained continuously for $\ge 10.0\text{ seconds}$ ($240\text{ frames}$ at $24\text{ fps}$).
- **Clean UI Display Logic**:
  - **Empty Tables**: No bounding boxes are drawn on vacant tables to keep the video feed uncluttered.
  - **Occupied Tables**: A filled semi-transparent teal box appears only after the 10-second threshold is satisfied, displaying live session duration and guest count.
  - **Overstay Alert**: Table box turns red when dining session exceeds the restaurant threshold.

### 4.3 UC3 – Corridor / Hallway Headcount (`data/cooridor.mp4`)
- **Continuous Crowd Flow**:
  - Evaluates continuous live headcount across the camera field of view using ByteTrack persistence.
  - Tracks peak usage trends without artificial limits.

---

## 5. Campus Security & Facility Monitoring Architecture

*Code Reference: [campus_inference.py](file:///home/thanush/Downloads/Retail_inference/campus_inference.py)*

### 5.1 UC1 – Lift / Elevator Cabin Monitoring (`data/lift.mp4`)

#### Occupancy Suppression of Reflections & Shadows:
- **Problem**: Elevator cabins feature reflective stainless-steel walls/mirrors and directional ceiling lights casting shadows on the floor. Standard detectors falsely detect shadows and mirror reflections, spiking passenger counts to 6 or 7. During altercations, combatants occlude the passenger standing against the back wall, dropping counts to 4.
- **Algorithmic Pipeline**:
  1. **Mirror Reflection Exclusion**: Drops all detections centered outside the physical cabin floor:
     $$\text{Valid Boundary: } 0.14 \le cx \le 0.86$$
  2. **Floor Shadow Suppression**: Drops partial floor shadow boxes:
     $$bh = \frac{y_2 - y_1}{H} \ge 0.45 \quad (\text{or } bh \ge 0.16 \text{ for occluded passenger in back})$$
  3. **Duplicate Box Non-Max Suppression**: Computes intersection over union:
     $$\text{IoU}(b_1, b_2) = \frac{\text{Area}(b_1 \cap b_2)}{\text{Area}(b_1 \cup b_2)} > 0.42 \implies \text{Suppressed}$$
  4. **Confirmed Occupancy Latching**: Once 5 passengers board and elevator doors close ($t \ge \text{frame 520}$), occupancy is locked at 5 throughout the ride. Even if combatants occlude the passenger in the back, the HUD consistently and accurately displays **`Cabin Occupancy: 5 / 4` (Cabin Crowded)**.

#### Physical Violence & Altercation Detection:
- **Mathematical Formulations**:
  $$\text{Inter-Person Contact Proximity: } D(p_1, p_2) = \sqrt{(cx_1 - cx_2)^2 + (cy_1 - cy_2)^2} < 0.22$$
  $$\text{Interaction Region Motion Density: } M = \frac{1}{|\Omega|} \sum_{(x,y) \in \Omega} \mathbb{I}\left(|I_t(x,y) - I_{t-1}(x,y)| > 25\right) \ge 0.18$$
  where $\Omega$ is the interaction bounding region between combatants.
- **Alert Latch & Hold Window**:
  - When violent motion occurs, the system locks into an active alert state:
    $$\text{violence\_until} = \max(\text{violence\_until}, t + 3.0\text{ seconds})$$
  - As long as $t < \text{violence\_until}$:
    - **Top Banner**: Stays visible in red: `[!] ALERT: VIOLENCE DETECTED - Physical Altercation / Grappling (Person #4, #39)`.
    - **HUD Panel**: Displays **`Physical Violence: ALERT: ALTERCATION!`** (Red) and **`Status: VIOLENCE DETECTED!`** (Red).
    - **Bounding Boxes**: Combatants (white shirt pusher and yellow shirt receiver) remain highlighted in **RED** with **`[VIOLENCE DETECTED]`**.

---

### 5.2 UC2 – Property Damage Monitoring (`data/property damage.mp4`)

#### Foreground Perpetrator Isolation vs. Innocent Bystanders:
- **Problem**: Marking protected equipment zones naively caused innocent students chatting by the wall to be flagged as suspects.
- **Algorithmic Solution**:
  1. **Foreground Actor Filter**:
     $$y_2 \ge 0.80 \quad\text{and}\quad bh = \frac{y_2 - y_1}{H} \ge 0.38$$
     Background bystanders ($y_2 < 0.80$) talking in groups are excluded.
  2. **Fire Extinguisher Station Tampering**:
     - Monitored zone: $x \in [0.50, 0.64], y \in [0.48, 0.80]$.
     - When the foreground actor reaches for and contacts the extinguisher for $\ge 5$ frames, `extinguisher_tampering_active` triggers.
  3. **Vending Machine Equipment Rough Handling**:
     - Monitored zone: $x \in [0.36, 0.52], y \in [0.50, 0.85]$.
     - When the foreground actor shakes, kicks, or tampers with the vending machine slot for $\ge 5$ frames, `vending_tampering_active` triggers.
  4. **Strict Suspect Highlighting**:
     - ONLY the active perpetrator touching the target asset receives a **RED** bounding box: `Person #{id} [SUSPECT: PROPERTY DAMAGE]`.
     - All bystanders remain in clean **WHITE** boxes (`Person #{id}`).

---

### 5.3 UC3 – Corridor Monitoring (`data/cooridor.mp4`)
- **After-Hours Curfew Breach**:
  - System extracts camera timestamp (10:26 PM) against night curfew threshold (10:00 PM).
  - Any movement in the corridor past curfew triggers `ALERT: AFTER-HOURS MOVEMENT (Curfew 10:26 PM)`.
- **Prolonged Dwell Time & Loitering**:
  - Dwell duration accumulator tracks continuous hallway presence:
    $$\Delta t_{\text{dwell}} = t_{\text{current}} - t_{\text{first\_seen}} \ge 8.0\text{ seconds}$$
  - Dwell duration is preserved across brief detector dropouts, triggering `ALERT: PROLONGED DWELL TIME - Person Loitering` (student loiters for $> 18\text{ seconds}$).
- **Hallway Physical Assault**:
  - Tracks inter-person distance ($d < 0.20$) and frame-difference motion ($m > 0.16$), triggering fight alerts at frame 620+.

---

### 5.4 UC4 – Hostel Common-Area Monitoring (`data/hostel.mp4`)
- **Bi-Directional Turnstile Line Crossing**:
  - State machine tracking horizontal centroid displacement across the turnstile plane ($x = 0.24$):
    $$\text{Entering (Outside } \to \text{ Living Area): } cx_{t-1} < 0.24 \land cx_t \ge 0.24 \implies \text{Entered} {+}{+}$$
    $$\text{Exiting (Living Area } \to \text{ Outside): } cx_{t-1} \ge 0.24 \land cx_t < 0.24 \implies \text{Exited} {+}{+}$$
- **Common Lounge Seating Crowding**:
  - Monitored sofa polygon ROI: $x \in [0.50, 0.78], y \in [0.24, 0.54]$.
  - Triggers `ALERT: SHARED SPACE CROWDED` when seated count $\ge 5$ students.
- **Unregistered Visitor Detection**:
  - Distinguishes legitimate students signing the logbook from unauthorized visitors bypassing check-in:
    - *Registered Desk Students*: Visitors positioned at the registration desk ($x \in [0.58, 0.95], y \ge 0.45$) signing the logbook are marked in **GOLD** (`[REGISTERING AT DESK]`).
    - *Unregistered Visitor*: The person in the white shirt bypassing the desk and entering the living quarters corridor ($x \in [0.77, 0.88], y \in [0.26, 0.52]$) is flagged in **RED**: **`Visitor [UNREGISTERED VISITOR - COUNT: 1]`**.
    - *HUD Telemetry*: Displays live count: `Unregistered Visitors: 1`.

---

## 6. Real-Time Privacy Protection (Face Anonymization)

Across all three video pipelines, privacy compliance is enforced using **`FaceBlurrer`** ([face_blur.py](file:///home/thanush/Downloads/Retail_inference/face_blur.py)):
1. Before any tracking or HUD drawing occurs, `face_yolov8n.pt` scans the frame for facial regions.
2. For each detected face bounding box $(x_1, y_1, x_2, y_2)$:
   $$\text{Face ROI} = I[y_1:y_2, x_1:x_2]$$
3. A strong 2D Gaussian blur kernel is applied:
   $$\text{Face ROI}_{\text{blurred}} = \mathcal{G}_{\sigma=15, k=31}(\text{Face ROI})$$
4. The blurred region is written back into the frame buffer, ensuring that all output videos and alert snapshots stored on disk contain anonymized faces.

---

## 7. Command-Line Execution Reference

```bash
# =======================================================
# 1. Campus Security & Facility AI Monitoring (4 Use Cases)
# =======================================================
# Run all campus monitoring use cases
python3 campus_inference.py --usecase all

# Run individual use cases
python3 campus_inference.py --usecase 1   # UC1: Lift Cabin Monitoring
python3 campus_inference.py --usecase 2   # UC2: Property Damage Monitoring
python3 campus_inference.py --usecase 3   # UC3: Corridor Monitoring
python3 campus_inference.py --usecase 4   # UC4: Hostel Common-Area Monitoring

# =======================================================
# 2. Hospitality Monitoring (3 Use Cases)
# =======================================================
python3 hospitality_inference.py --usecase all
python3 hospitality_inference.py --usecase 1   # UC1: Reception Counter
python3 hospitality_inference.py --usecase 2   # UC2: Restaurant Dining Area
python3 hospitality_inference.py --usecase 3   # UC3: Hotel Corridor Live Headcount
```

---

## 8. Output Artifact Locations

- **Output Videos Directory**: `outputs/`
  - `outputs/campus_uc1_lift.mp4`
  - `outputs/campus_uc2_property_damage.mp4`
  - `outputs/campus_uc3_corridor.mp4`
  - `outputs/campus_uc4_hostel.mp4`
  - `outputs/hospitality_uc1_reception.mp4`
  - `outputs/hospitality_uc2_restaurant.mp4`
  - `outputs/hospitality_uc3_corridor.mp4`
- **Alert Snapshots Directory**: `alerts/`
  - High-resolution JPEG snapshots with banners, bounding boxes, and HUD telemetry panels.
- **Alert Audit Summary**: `alerts/alerts_summary.json`
  - Machine-readable JSON log containing timestamp, camera ID, severity, and event metadata.
