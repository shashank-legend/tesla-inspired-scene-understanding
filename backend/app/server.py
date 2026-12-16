"""FastAPI server: serves the 3D dashboard and streams scene JSON over a WebSocket.

Run (from the backend folder):
    python -m uvicorn app.server:app --port 8000        (use .venv\\Scripts\\python on Windows)
Then open http://localhost:8000
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from .config import CONFIG, WEATHER_FACTORS
from .pipeline import IndiaSimSource, SimSource, VideoSource

ROOT = Path(__file__).resolve().parents[2]
VIDEO_DIR = ROOT / "videos"
FRONTEND_DIR = ROOT / "frontend"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load CLIP in the background while the page opens, so the first video starts quickly."""
    from .pipeline import get_classifier, get_depth
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, get_classifier)
    loop.run_in_executor(None, get_depth)
    yield


app = FastAPI(title="Vision Dashboard", lifespan=lifespan)


@app.get("/api/health")
def health():
    """Liveness probe (used by CI and Docker-style deployments)."""
    return {"status": "ok"}


@app.get("/api/config")
def get_config():
    """The tunable numbers the pipeline is running with (useful for the report and debugging)."""
    return {"risk": dataclasses.asdict(CONFIG.risk), "camera": dataclasses.asdict(CONFIG.camera),
            "weather_factors": WEATHER_FACTORS}


@app.get("/api/videos")
def list_videos():
    VIDEO_DIR.mkdir(exist_ok=True)
    return sorted(p.name for p in VIDEO_DIR.iterdir() if p.suffix.lower() in VIDEO_EXT)


def make_source(name: str):
    if name == "sim":
        return SimSource()
    if name == "sim_india":
        return IndiaSimSource()
    path = (VIDEO_DIR / name).resolve()
    if path.parent != VIDEO_DIR.resolve() or not path.exists():   # no path traversal
        raise FileNotFoundError(name)
    return VideoSource(str(path))


@app.websocket("/ws")
async def ws_scene(ws: WebSocket):
    """Protocol: client sends {"cmd": "load", "source": "sim" | "<video file>"},
    {"cmd": "pause"}, {"cmd": "play"}, {"cmd": "weather", "value": "day|night|rain|fog"}.
    Server pushes scene messages."""
    await ws.accept()
    state = {"source": None, "pending": None, "playing": True, "alive": True, "weather": "day"}

    async def reader():
        # Commands arrive here; the streaming loop below picks them up.
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                cmd = msg.get("cmd")
                if cmd == "load":
                    state["pending"] = msg.get("source", "sim")
                elif cmd in ("pause", "play"):
                    state["playing"] = cmd == "play"
                elif cmd == "weather":
                    state["weather"] = msg.get("value", "day")
                    if state["source"]:
                        state["source"].weather = state["weather"]
        except (WebSocketDisconnect, RuntimeError):
            state["alive"] = False

    reader_task = asyncio.create_task(reader())
    try:
        while state["alive"]:
            if state["pending"] is not None:
                name, state["pending"] = state["pending"], None
                if state["source"]:
                    state["source"].close()
                    state["source"] = None
                await ws.send_text(json.dumps({"type": "status", "text": f"Loading {name}..."}))
                try:
                    state["source"] = await asyncio.to_thread(make_source, name)
                    state["source"].weather = state["weather"]
                    state["playing"] = True
                    await ws.send_text(json.dumps({"type": "status", "text": f"Running: {name}"}))
                except Exception as e:  # report errors to the UI instead of crashing
                    await ws.send_text(json.dumps({"type": "error", "text": str(e)}))
            src = state["source"]
            if not (src and state["playing"]):
                await asyncio.sleep(0.1)
                continue
            t0 = time.perf_counter()
            try:
                scene = await asyncio.to_thread(src.next_scene)
            except Exception as e:     # a pipeline bug must be visible, not silently end the stream
                traceback.print_exc()
                await ws.send_text(json.dumps({"type": "error", "text": f"pipeline: {e}"}))
                state["source"] = None
                continue
            await ws.send_text(json.dumps(scene))
            # don't run faster than the source's native frame rate
            budget = 1.0 / src.fps - (time.perf_counter() - t0)
            await asyncio.sleep(max(budget, 0.001))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        reader_task.cancel()
        if state["source"]:
            state["source"].close()


class NoCacheStatic(StaticFiles):
    """Dashboard files change while developing: make the browser revalidate instead of using stale copies."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/", NoCacheStatic(directory=FRONTEND_DIR, html=True), name="frontend")
