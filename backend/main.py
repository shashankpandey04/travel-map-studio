"""Async FastAPI backend for concurrent Travel Timeline video rendering."""
import asyncio
import json
import multiprocessing
import os
import re
import shutil
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

try:
    from backend.renderer import CACHE, parse_label, render
except ImportError:
    from renderer import CACHE, parse_label, render

JOBS_DIR = CACHE / "jobs"
MAX_CONCURRENCY = max(1, int(os.getenv("RENDER_CONCURRENCY", "4")))
MAX_UPLOAD_BYTES = max(1, int(os.getenv("MAX_UPLOAD_MB", "250"))) * 1024 * 1024
JOB_TTL_SECONDS = max(60, int(os.getenv("JOB_TTL_SECONDS", "3600")))
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
] or ["*"]

_jobs: dict[str, dict[str, Any]] = {}
_executor: ProcessPoolExecutor | None = None
_mp_manager: Any = None
_progress_queue: Any = None
_cleanup_task: asyncio.Task | None = None
_progress_task: asyncio.Task | None = None


def _render_worker(
    job_id: str,
    source_path_str: str,
    output_path_str: str,
    year: int,
    title: str | None,
    seconds: int,
    parsed_labels: list[tuple[str, float, float]],
    workers: int,
    progress_queue: Any,
) -> dict[str, Any]:
    """Top-level picklable worker executed in a separate process per render job."""
    def say(text: str) -> None:
        try:
            progress_queue.put_nowait((job_id, text))
        except Exception:
            pass

    return render(
        source=Path(source_path_str),
        output=Path(output_path_str),
        year=year,
        title=title,
        seconds=seconds,
        extra=parsed_labels,
        say=say,
        workers=workers,
    )


def _parse_labels_field(raw: str) -> list[tuple[str, float, float]]:
    raw = (raw or "").strip()
    if not raw:
        return []
    items: list[str] = []
    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("labels must be a list")
        items = [str(x).strip() for x in parsed if str(x).strip()]
    else:
        items = [line.strip() for line in re.split(r"[\r\n;]+", raw) if line.strip()]
    return [parse_label(item) for item in items]


def _serialize_job(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
        "year": job["year"],
        "title": job["title"],
        "seconds": job["seconds"],
        "labels": job["labels"],
        "filename": job["filename"],
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "finished_at": job["finished_at"],
        "error": job["error"],
        "stats": job["stats"],
        "video_url": f"/api/jobs/{job['job_id']}/video" if job["status"] == "completed" else None,
    }


def _apply_progress(job_id: str, text: str) -> None:
    job = _jobs.get(job_id)
    if not job:
        return
    job["message"] = text
    m = re.search(r"(\d+)\s*%", text)
    if m:
        job["progress"] = min(99, max(job["progress"], int(m.group(1))))
    elif text.startswith("Building the map"):
        job["progress"] = max(job["progress"], 8)
    elif text.startswith("Reading timeline"):
        job["progress"] = max(job["progress"], 4)


async def _progress_loop() -> None:
    while True:
        if _progress_queue is not None:
            while True:
                try:
                    job_id, text = _progress_queue.get_nowait()
                    _apply_progress(job_id, text)
                except Exception:
                    break
        await asyncio.sleep(0.25)


async def _cleanup_loop() -> None:
    while True:
        await asyncio.sleep(60)
        now = time.time()
        expired = [
            jid
            for jid, j in list(_jobs.items())
            if j["status"] in ("completed", "failed")
            and j["finished_at"] is not None
            and (now - j["finished_at"]) > JOB_TTL_SECONDS
        ]
        for jid in expired:
            _jobs.pop(jid, None)
            shutil.rmtree(JOBS_DIR / jid, ignore_errors=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _executor, _mp_manager, _progress_queue, _cleanup_task, _progress_task
    CACHE.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    _mp_manager = multiprocessing.Manager()
    _progress_queue = _mp_manager.Queue()
    _executor = ProcessPoolExecutor(max_workers=MAX_CONCURRENCY)
    _progress_task = asyncio.create_task(_progress_loop())
    _cleanup_task = asyncio.create_task(_cleanup_loop())
    try:
        yield
    finally:
        for t in (_progress_task, _cleanup_task):
            if t is not None:
                t.cancel()
        _progress_task = None
        _cleanup_task = None
        if _executor is not None:
            _executor.shutdown(wait=False, cancel_futures=True)
            _executor = None
        if _mp_manager is not None:
            _mp_manager.shutdown()
            _mp_manager = None
        _progress_queue = None


app = FastAPI(title="Travel Timeline Video API", version="2.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _execute_job(job_id: str) -> None:
    job = _jobs[job_id]
    job_dir = JOBS_DIR / job_id
    source_path = job_dir / "timeline.json"
    output_path = job_dir / "travel.mp4"

    job["status"] = "running"
    job["started_at"] = time.time()
    job["message"] = "Starting render"

    per_job_workers = max(2, min(4, (os.cpu_count() or 4) // max(1, min(MAX_CONCURRENCY, 2))))
    loop = asyncio.get_running_loop()
    try:
        assert _executor is not None
        stats = await loop.run_in_executor(
            _executor,
            _render_worker,
            job_id,
            str(source_path),
            str(output_path),
            job["year"],
            job["title"] or None,
            job["seconds"],
            job["parsed_labels"],
            per_job_workers,
            _progress_queue,
        )
        job["status"] = "completed"
        job["progress"] = 100
        job["stats"] = stats
        job["finished_at"] = time.time()
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["message"] = f"Error: {exc}"
        job["finished_at"] = time.time()
    finally:
        source_path.unlink(missing_ok=True)


@app.get("/api/health")
async def health():
    active = sum(1 for j in _jobs.values() if j["status"] == "running")
    queued = sum(1 for j in _jobs.values() if j["status"] == "queued")
    return {
        "status": "ok",
        "active_jobs": active,
        "queued_jobs": queued,
        "total_jobs": len(_jobs),
        "max_concurrency": MAX_CONCURRENCY,
    }


@app.get("/api/jobs")
async def list_jobs(
    client_id: str | None = Query(default=None),
    x_client_id: str | None = Header(default=None),
):
    cid = (client_id or x_client_id or "").strip()
    items = _jobs.values()
    if cid:
        items = [j for j in items if j.get("client_id") == cid]
    ordered = sorted(items, key=lambda j: j["created_at"], reverse=True)
    return {"jobs": [_serialize_job(j) for j in ordered[:30]]}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _serialize_job(job)


@app.post("/api/jobs", status_code=202)
async def create_job(
    file: UploadFile = File(...),
    year: int = Form(default_factory=lambda: datetime.now().year),
    title: str = Form(""),
    seconds: int = Form(28),
    labels: str = Form(""),
    client_id: str = Form(""),
    x_client_id: str | None = Header(default=None),
):
    if seconds < 10 or seconds > 120:
        raise HTTPException(status_code=400, detail="Duration must be between 10 and 120 seconds.")

    try:
        parsed_labels = _parse_labels_field(labels)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid place label format (expected 'Name,lat,lon'): {exc}",
        ) from exc

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source_path = job_dir / "timeline.json"

    written = 0
    try:
        with open(source_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                    )
                out.write(chunk)
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {exc}") from exc
    finally:
        await file.close()

    if written == 0:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded Timeline.json file is empty.")

    owner = (client_id or x_client_id or "").strip()
    clean_title = title.strip()
    _jobs[job_id] = {
        "job_id": job_id,
        "client_id": owner,
        "status": "queued",
        "progress": 0,
        "message": "Queued for rendering",
        "year": year,
        "title": clean_title,
        "seconds": seconds,
        "labels": [f"{n},{la},{lo}" for n, la, lo in parsed_labels],
        "parsed_labels": parsed_labels,
        "filename": file.filename or "Timeline.json",
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
        "error": None,
        "stats": None,
    }

    asyncio.create_task(_execute_job(job_id))
    return _serialize_job(_jobs[job_id])


@app.get("/api/jobs/{job_id}/video")
async def get_video(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Video is not ready yet")
    video_path = JOBS_DIR / job_id / "travel.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Rendered video file missing")
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=f"travel_{job['year']}_{job_id[:6]}.mp4",
    )


@app.delete("/api/jobs/{job_id}")
async def delete_job(
    job_id: str,
    x_client_id: str | None = Header(default=None),
):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("client_id") and x_client_id and job["client_id"] != x_client_id.strip():
        raise HTTPException(status_code=403, detail="Not authorized to delete this job")
    if job["status"] in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Cannot delete an active render job")
    _jobs.pop(job_id, None)
    shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)
    return {"deleted": job_id}
