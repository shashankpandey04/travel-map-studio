# Travel Timeline Studio

Async multi-user travel animation generator built from Google Maps `Timeline.json`, split into a **FastAPI** async backend and a **Flask** + **Tailwind CSS (Material 3)** frontend.

## Architecture

- `backend/` — FastAPI async API (`backend/main.py`) + core renderer (`backend/renderer.py`) with isolated per-job workspaces, per-user job isolation (`X-Client-Id`), upload size limits (`MAX_UPLOAD_MB`), automatic job TTL cleanup (`JOB_TTL_SECONDS`), and thread-safe map asset caching.
- `frontend/` — Flask web app (`frontend/app.py`) serving the Materialistic UI (`frontend/templates/index.html`) and proxying `/api/*` requests (including range-enabled MP4 video streaming) to the FastAPI backend.
- `travel_video.py` — Original standalone CLI/server script (preserved).

## Local Development

1. **Start the FastAPI backend** (port `8000`):
   ```powershell
   .\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start the Flask frontend** (port `5000`):
   ```powershell
   .\.venv\Scripts\python.exe -m frontend.app
   ```
3. Open `http://127.0.0.1:5000` in your browser.

## Hosting Online

### Option 1: Docker Compose (VPS / Cloud VM)
```bash
docker compose up --build -d
```
- Frontend listens on port `5000` (`http://<your-server>:5000`).
- Natural Earth map data is persisted in the `travel_cache` Docker volume.

### Option 2: Render / Railway / Fly.io
- Deploy **Backend** using `Dockerfile.backend` (health check: `/api/health`).
- Deploy **Frontend** using `Dockerfile.frontend` (health check: `/healthz`) with `BACKEND_URL` pointing to your backend service URL.
- A ready-to-use `render.yaml` blueprint is included.

### Environment Variables

| Service | Variable | Default | Description |
|---|---|---|---|
| Backend | `PORT` | `8000` | Listen port |
| Backend | `TRAVEL_CACHE_DIR` | `~/.travel_timeline` | Map cache & job workspace directory |
| Backend | `RENDER_CONCURRENCY` | `4` | Max simultaneous video renders |
| Backend | `MAX_UPLOAD_MB` | `250` | Max `Timeline.json` upload size |
| Backend | `JOB_TTL_SECONDS` | `3600` | Auto-delete finished jobs after N seconds |
| Frontend | `PORT` | `5000` | Listen port |
| Frontend | `BACKEND_URL` | `http://127.0.0.1:8000` | FastAPI backend URL (for server-side proxy) |
| Frontend | `PUBLIC_BACKEND_URL` | *(empty)* | Optional public FastAPI URL so the browser calls the backend directly (avoids proxy timeouts on separate cloud services) |
| Frontend | `MAX_UPLOAD_MB` | `250` | Max upload size forwarded by Flask |
