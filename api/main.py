"""FastAPI backend for the Traffic Violation Analyzer.

Run:
    .venv\\Scripts\\python.exe -m uvicorn api.main:app --reload --port 8000
Docs at http://127.0.0.1:8000/docs
"""

import json
import os
import pathlib
import shutil
import subprocess

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from tva.api.agent_runner import AgentRunner
from tva.api.service import Analyzer
from tva.api.stream_manager import StreamManager
from tva.pipeline.store import EvidenceStore

# download weights before any model is loaded (no-op if already present)
subprocess.run(["python", "scripts/download_models.py"], check=True)

app = FastAPI(title="Traffic Violation Analyzer API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

store = EvidenceStore()
analyzer = Analyzer(store=store)        # loads models once at startup
# stream reuses the analyzer's models so its agentic workers don't re-load them
stream = StreamManager(store=store, analyzer=analyzer)
agent_runner = AgentRunner(store=store, analyzer=analyzer)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "could not decode image"}, status_code=400)
    return analyzer.analyze(img)


@app.post("/api/analyze/stream")
async def analyze_stream(file: UploadFile = File(...)):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "could not decode image"}, status_code=400)

    def gen():
        for ev in agent_runner.stream(img):
            yield json.dumps(ev) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/api/violations")
def violations(route: str = None, type: str = None,
               plate: str = None, camera: str = None):
    return store.query(violation=type, route=route, plate=plate,
                       camera=camera, limit=200)


@app.get("/api/violations/summary")
def summary():
    return store.summary()


@app.get("/api/evidence/{rec_id}/image")
def evidence_image(rec_id: str):
    path = store.objects.url(f"{rec_id}.jpg")
    if not os.path.exists(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/review/{rec_id}")
def review(rec_id: str, action: str):
    if not store.get(rec_id):
        return JSONResponse({"error": "not found"}, status_code=404)
    route = "AUTO_ISSUE" if action == "confirm" else "DISMISSED"
    store.update_route(rec_id, route)
    return {"id": rec_id, "route": route}


@app.post("/api/stream/start")
def stream_start(source: str = "data/samples/traffic.mp4", camera: str = "traffic",
                 assume_red: bool = True, fps: float = 10, max: int = 20,
                 budget: int = 0):
    return stream.start(source, camera=camera, assume_red=assume_red, fps=fps,
                        max_jobs=max, budget=budget)


@app.post("/api/stream/upload")
async def stream_upload(file: UploadFile = File(...), camera: str = "traffic",
                        assume_red: bool = True, max: int = 20, budget: int = 0):
    os.makedirs("uploads", exist_ok=True)
    path = os.path.join("uploads", file.filename)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return stream.start(path, camera=camera, assume_red=assume_red,
                        max_jobs=max, budget=budget)


@app.get("/api/stream/status")
def stream_status():
    return stream.status()


@app.get("/api/stream/current")
def stream_current():
    return stream.current or {}


@app.get("/api/stream/results")
def stream_results(limit: int = 12):
    out = []
    for r in store.recent(limit):
        steps = []
        if r.get("reasoning"):
            try:
                steps = json.loads(r["reasoning"]).get("steps", [])
            except json.JSONDecodeError:
                pass
        out.append({"id": r["id"], "type": r["violation_type"],
                    "plate": r["plate"], "route": r["route"],
                    "timestamp": r["timestamp"], "steps": steps})
    return out


@app.post("/api/stream/stop")
def stream_stop():
    return stream.stop()


# Serve the React build as a fallback — mount LAST so /api/* routes win.
_dist = pathlib.Path("frontend/dist")
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="ui")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
