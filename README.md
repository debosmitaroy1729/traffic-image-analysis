# VERDICT

**Vision-Enhanced Reasoning for Decidable Infractions and Citation in Traffic**

A computer-vision + agentic pipeline that ingests traffic imagery (single images or live video), detects road users, identifies violations, reads license plates, cites the applicable law, and produces auditable, routed evidence — orchestrated by a ReAct agent.

> **Design contract:** Specialists detect & measure; the VLM/agent reasons. Abstain when unsure — maximize recall into REVIEW, precision into AUTO_ISSUE. A missed violation is a deferral; a wrong one is unacceptable.

---

## How it works

```
image / video
    │
    ▼
Stage 1 — Scene Classification
    │   Heuristic (brightness, contrast, Laplacian) or VLM
    │   Outputs: CLEAN / NIGHT / HAZY / BLUR / GLARE
    ▼
Stage 2 — Adaptive Enhancement + Pyramidal Tiling
    │   HAZY → CLAHE · NIGHT → gamma + CLAHE · BLUR → unsharp
    │   Congested scenes: tiled detection → NMS merge (3× recall gain)
    ▼
Detect + Track — YOLO11 + ByteTrack
    │   Persistent track_id per vehicle (dedup: 162 escalations from 407 frames)
    │   Pose actor graph (hip-anchored, keypoint-similarity dedup)
    ▼
Violation Checks
    │   Appearance  → helmet (hybrid: local YOLO ∪ VLM-per-rider)
    │                  triple riding (SAM 3 head count + pose authority)
    │                  seat-belt (VLM on de-glared windshield crop)
    │                  mobile-phone use (VLM on driver/rider)
    │   Geometry    → stop-line (vehicle resting past line on RED)
    │   Sequence    → red-light (crossing on RED), wrong-side (heading vs flow),
    │                  illegal U-turn (~180° reversal in zone),
    │                  illegal parking (dwell in no-parking zone),
    │                  over-speeding (calibrated speed vs limit),
    │                  jaywalking (pedestrian on carriageway)
    │   (direction/speed checks read a shared motion/heading model with a
    │    learned per-region flow field — works uncalibrated + two-way;
    │    a VLM orientation tie-break catches stopped wrong-way vehicles)
    ▼
Plate Recognition
    │   YOLO11 plate detector → VLM OCR (robust on varied / angled / foreign plates)
    │   Offender linking by containment (io_min): anti-misattribution
    ▼
RAG Rule Retrieval
    │   Markdown knowledge base → sentence-transformer embeddings → cosine retrieval
    │   Returns legal section, penalty, exemptions, detection criteria
    ▼
Evidence + Routing
    │   AUTO_ISSUE  — confident violation + readable plate
    │   REVIEW      — uncertain (low conf / unreadable plate / counter disagreement)
    │   DEFER       — sequence violation, uncalibrated camera, or single frame
    ▼
Storage — SQLite + filesystem object store (Postgres/S3-swappable)
```

Everything above is **orchestrated by a ReAct agent** (Thought → Action → Observation → finalize), whose reasoning is persisted alongside each evidence record.

---

## Violation families

| Family | Examples | Decidable from | Technique | Decided in |
|---|---|---|---|---|
| Appearance | helmet, triple-riding, **seat-belt**, **mobile-phone use** | single image | detectors / pose / segmentation / VLM | agentic worker |
| Geometry | **stop-line** | image + scene model | calibrated polygon + signal state | producer |
| Sequence | red-light, **wrong-side**, **illegal U-turn**, **illegal parking**, **over-speeding**, **jaywalking** | multiple frames | tracking + motion/heading model + scene model | producer |

**Eleven** violation types are wired end-to-end. Appearance checks run in the
agentic worker pool (off the frame loop); geometry/sequence checks are decided
cheaply in the producer from track trajectories + a shared motion/heading model,
then sent to the worker only to read the plate and cite the law. Wrong-side also
has a VLM **orientation** tie-break for *stopped* offenders, and **jaywalking**
covers a pedestrian — not just vehicles.

---

## Architecture

```
src/tva/
  common/       schemas, geometry helpers
  models/       detector, pose, sam3, vlm        — model wrappers (YOLO, SAM 3, VLM)
  scene/        classifier, enhance, tiling      — Stage 1 + 2
  perception/   actor_graph, plate, motion       — association, plate OCR,
                                                   motion/heading + flow field
  violations/   helmet, triple, seatbelt, phone, — appearance checks (incl.
                orientation,                       static wrong-way tie-break) +
                signal, direction, parking,        geometry/sequence monitors
                speed, pedestrian
  rules/        retriever                        — RAG over data/rules/*.md
  pipeline/     linking, evidence, analytics     — offender linking, store, routing
  agent/        tools, react                     — ReAct loop + tool definitions
  stream/       pipeline, jobqueue, job_agent,   — real-time video path
                worker, monitor, source
  context/      store                            — per-camera geometry + signal
  api/          main, stream_manager, service    — FastAPI backend
frontend/       React + Vite + Recharts          — UI

data/rules/     traffic-law knowledge base (markdown, one file per violation type)
data/samples/   test images and sample video
scripts/        run_*.py demos, calibrate_camera.py, download_models.py
docs/           PIPELINE.md (full deep-dive)
config/cameras/ per-camera YAML (stop-line, signal ROI, travel_dir, no-parking zone)
```

### Real-time streaming path

The video pipeline separates fast local work from slow agentic work:

```
Producer (frame loop — never blocks)
  · YOLO11 detect + ByteTrack
  · Geometry/sequence (need the trajectory + scene model):
      red-light, stop-line, wrong-side, illegal U-turn,
      illegal parking, over-speeding, jaywalking        → CONCRETE job → queue
  · Vehicle confirmed (two- or four-wheeler)            → CANDIDATE job → queue

Durable Job Queue (DurableJobQueue)
  · Disk-persisted, at-least-once, crash-recoverable
  · Bounded + backpressure (block | drop)

Agentic Worker Pool (autoscaled, rate-limited)
  · CANDIDATE → full agent (the agent picks checks by vehicle type):
      perceive → check_helmet (hybrid) → check_triple_riding (SAM 3)
                → check_seatbelt → check_phone_use → check_orientation
                → read_plates → lookup_rule → finalize
      0–N evidence records (one per violation; a clean vehicle → none)
  · CONCRETE → finalize agent:
      read_plates → lookup_rule → one record for the known violation

Budget + token-bucket rate limiter gate all VLM/API calls.
Autoscaler adjusts worker count on queue lag (mirrors Kubernetes HPA).
```

Steps stream live to the UI — reasoning and violation badges appear as the agent works, not just at the end.

---

## Setup

### Prerequisites

- Python 3.11+
- Node.js 18+ (frontend)
- CUDA GPU recommended; CPU works but is slow

### Backend

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .

copy .env.example .env   # fill in keys (see below)
.venv\Scripts\python.exe scripts\download_models.py
```

### Frontend

```powershell
cd frontend
npm install
```

### API keys (`.env`)

| Key | Service | Used for |
|---|---|---|
| `OPENROUTER_API_KEY` | [OpenRouter](https://openrouter.ai) | VLM (plate OCR, scene, agent reasoning) |
| `FAL_KEY` | [fal.ai](https://fal.ai) | SAM 3 head counting (triple-riding) |
| `HF_TOKEN` | Hugging Face | Model weight downloads |

SAM 3 results are cached by image hash (`.cache/`) — subsequent runs on the same crop are free.

---

## Running

### Start the backend

```powershell
.venv\Scripts\activate
uvicorn api.main:app --reload
```

Backend is available at `http://127.0.0.1:8000`.

> If you get `[WinError 10013]`, another process is holding port 8000. Find and kill it:
> ```powershell
> netstat -ano | Select-String ":8000"
> Stop-Process -Id <PID> -Force
> ```

### Start the frontend

```powershell
cd frontend
npm run dev
```

Frontend is available at `http://localhost:5173` — it proxies `/api` to the backend automatically.

---

## Usage

### Web UI (recommended)

Open `http://localhost:5173` and use the three panels:

- **Analyze** — upload a single image; the agent's reasoning streams live, step by step, with an annotated result at the end.
- **Stream** — upload a video or use the sample clip; two-wheelers and red-light offenders are processed by the agentic worker pool. Violation badges appear live as each offender's agent loop runs.
- **Dashboard** — KPI cards + charts over the evidence stored so far.

### CLI scripts

```powershell
# full agentic pipeline on one image
.venv\Scripts\python.exe scripts\run_agent.py data\samples\triple.jpg

# individual stages
.venv\Scripts\python.exe scripts\run_detect.py   data\samples\bus.jpg
.venv\Scripts\python.exe scripts\run_triple.py   data\samples\triple.jpg
.venv\Scripts\python.exe scripts\run_plate.py    data\samples\riders1.jpg
.venv\Scripts\python.exe scripts\run_link.py     data\samples\riders1.jpg
.venv\Scripts\python.exe scripts\run_evidence.py data\samples\triple.jpg
.venv\Scripts\python.exe scripts\run_analytics.py --route REVIEW
```

### Camera calibration (for red-light / stop-line)

```powershell
.venv\Scripts\python.exe scripts\calibrate_camera.py --camera traffic --video data\samples\traffic.mp4
```

Produces `config/cameras/traffic.yaml` (stop-line polygon, signal ROI, lane vectors). Without calibration, geometry/sequence violations are deferred.

---

## Key design decisions

### Why hybrid helmet detection?

Neither approach alone is reliable:
- **Local YOLO model** — fast and precise in-distribution, but fragile on unusual angles or small heads.
- **VLM per rider** — generalizes far better, but depends on API availability and costs money.

VERDICT runs both and **unions** the results (IoU-deduped): in-distribution recall from the model, OOD recall from the VLM.

### Why SAM 3 for triple-riding?

Counting bodies fails under occlusion (a pillion behind a rider merges into one box). VERDICT counts **heads** via SAM 3's promptable segmentation (`"head"`), which keeps overlapping heads separable where NMS would merge them. The pose body count is used as the authority to gate the decision: `bodies > 2 → TRIPLE_RIDING`; `heads ≥ 4` with `bodies = 2 → REVIEW` (occlusion hint, not a conviction).

### Why a job queue for the streaming path?

The appearance checks (helmet hybrid + triple riding) are expensive — they involve VLM calls and a remote SAM 3 API. Blocking the frame loop on them would lose frames and cause cascading lag. The queue decouples producer (fast, local, never blocks) from consumer (slow, agentic, paced by budget + rate limiter + autoscaler).

### Why heading + a learned flow field for wrong-side / U-turns?

Direction is a **maneuver, not a pose** — and the naive test ("motion opposes the lane vector") fires on every legal **U-turn** and lane change. VERDICT instead reads a shared motion/heading model: it charges wrong-side only on a **sustained, low-curvature** run against the reference, so a *turning* vehicle is excluded; and it detects an **illegal U-turn** from the ~180° heading **reversal** inside a no-U-turn zone — the same cue that suppresses the wrong-side false positive. The reference direction is **learned per region** from traffic consensus (most vehicles obey the lane, so the modal local heading *is* legal), which means wrong-side works on an **uncalibrated** camera and on **two-way roads** where a single global flow vector would cancel to zero. Findings off the *learned* flow route to REVIEW; only a *calibrated* lane auto-issues.

A **stationary** vehicle facing the wrong way has no motion heading, so the worker adds an **uncorrelated** VLM **orientation** tie-break: it reads the vehicle's facing direction from appearance and flags wrong-way (REVIEW) when it opposes the legal direction. Motion covers the moving offender, appearance covers the stopped one — the same "uncorrelated verification" idea behind the helmet and triple-riding checks. The same motion model also powers **over-speeding** (average px/frame → km/h with a pixel→metre scale; monocular speed is an estimate, so it's REVIEW-routed) — a unique reuse of machinery already on the frame loop.

### Why ReAct over an if-ladder?

Adding a new violation type = adding a tool. The agent decides which checks the scene warrants; the control flow is reasoning, not branching code. The same reasoning is persisted and exposed in the UI — the auditor sees exactly why each decision was made.

### Routing philosophy

- **AUTO_ISSUE** requires confident violation **and** a readable plate (both conditions, not one).
- **REVIEW** captures anything uncertain — low confidence, no plate, counter disagreement. Humans resolve it.
- **DEFER** for sequence/geometry violations on uncalibrated cameras or single frames.

Missed ≠ wrong. Over-recall into REVIEW is safe; false AUTO_ISSUE is not.

---

## Tech stack

| Layer | Technology |
|---|---|
| Detection + tracking | YOLO11 + ByteTrack (Ultralytics) |
| Segmentation | SAM 3 via fal.ai |
| VLM / agent | OpenRouter (OpenAI-compatible) |
| RAG embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Computer vision | OpenCV + PyTorch (CUDA) |
| Backend | FastAPI + Uvicorn |
| Storage | SQLite + filesystem (Postgres/S3-swappable) |
| Frontend | React + Vite + Recharts |

---

## Honest limitations

- **2-D depth ambiguity** — a pedestrian behind a bike can appear to sit on it. Mitigated by hip-anchored association and keypoint dedup; truly fixed only with depth estimation or multi-frame co-motion.
- **OOD model fragility** — the local helmet and plate models are only as good as their training distribution. Mitigated by VLM hybrids; truly fixed by fine-tuning on local data.
- **LLM dependency** — the agent needs a working VLM; free-tier rate limits make it intermittently unavailable. The budget + rate limiter + queue contain cost and pace calls, but not availability.
- **Single-node** — the queue and DB are local. Production swap: Kafka + Postgres + S3 + Kubernetes HPA. The interfaces are already shaped for those components.

---

For a full deep-dive into every stage, see [docs/PIPELINE.md](docs/PIPELINE.md).
