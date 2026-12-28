"""Flask frontend server and BFF proxy for Travel Timeline Studio."""
import os
from datetime import datetime

import requests
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

_raw_backend = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").strip().rstrip("/")
BACKEND_URL = _raw_backend if _raw_backend.startswith(("http://", "https://")) else f"http://{_raw_backend}"
PUBLIC_BACKEND_URL = os.getenv("PUBLIC_BACKEND_URL", "").strip().rstrip("/")
MAX_UPLOAD_MB = max(1, int(os.getenv("MAX_UPLOAD_MB", "250")))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def _backend_error(exc: Exception):
    return jsonify({"detail": f"Backend service unavailable ({BACKEND_URL}): {exc}"}), 502


def _client_headers() -> dict[str, str]:
    cid = request.headers.get("X-Client-Id", "").strip()
    return {"X-Client-Id": cid} if cid else {}


@app.get("/")
def index():
    return render_template(
        "index.html",
        default_year=datetime.now().year,
        api_base=PUBLIC_BACKEND_URL,
    )


@app.get("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.get("/api/health")
def proxy_health():
    try:
        resp = requests.get(f"{BACKEND_URL}/api/health", timeout=10)
        return Response(
            resp.content,
            status=resp.status_code,
            content_type=resp.headers.get("Content-Type", "application/json"),
        )
    except requests.RequestException as exc:
        return _backend_error(exc)


@app.get("/api/jobs")
def proxy_list_jobs():
    try:
        resp = requests.get(
            f"{BACKEND_URL}/api/jobs",
            headers=_client_headers(),
            params=request.args,
            timeout=20,
        )
        return Response(
            resp.content,
            status=resp.status_code,
            content_type=resp.headers.get("Content-Type", "application/json"),
        )
    except requests.RequestException as exc:
        return _backend_error(exc)


@app.post("/api/jobs")
def proxy_create_job():
    if "file" not in request.files:
        return jsonify({"detail": "Please attach a Timeline.json file."}), 400
    uploaded = request.files["file"]
    files = {
        "file": (
            uploaded.filename or "Timeline.json",
            uploaded.stream,
            uploaded.mimetype or "application/json",
        )
    }
    data = {
        "year": request.form.get("year", str(datetime.now().year)),
        "title": request.form.get("title", ""),
        "seconds": request.form.get("seconds", "28"),
        "labels": request.form.get("labels", ""),
        "client_id": request.form.get("client_id", ""),
    }
    try:
        resp = requests.post(
            f"{BACKEND_URL}/api/jobs",
            files=files,
            data=data,
            headers=_client_headers(),
            timeout=300,
        )
        return Response(
            resp.content,
            status=resp.status_code,
            content_type=resp.headers.get("Content-Type", "application/json"),
        )
    except requests.RequestException as exc:
        return _backend_error(exc)


@app.get("/api/jobs/<job_id>")
def proxy_get_job(job_id: str):
    try:
        resp = requests.get(f"{BACKEND_URL}/api/jobs/{job_id}", timeout=20)
        return Response(
            resp.content,
            status=resp.status_code,
            content_type=resp.headers.get("Content-Type", "application/json"),
        )
    except requests.RequestException as exc:
        return _backend_error(exc)


@app.delete("/api/jobs/<job_id>")
def proxy_delete_job(job_id: str):
    try:
        resp = requests.delete(
            f"{BACKEND_URL}/api/jobs/{job_id}",
            headers=_client_headers(),
            timeout=20,
        )
        return Response(
            resp.content,
            status=resp.status_code,
            content_type=resp.headers.get("Content-Type", "application/json"),
        )
    except requests.RequestException as exc:
        return _backend_error(exc)


@app.get("/api/jobs/<job_id>/video")
def proxy_get_video(job_id: str):
    fwd_headers = {}
    if "Range" in request.headers:
        fwd_headers["Range"] = request.headers["Range"]
    try:
        resp = requests.get(
            f"{BACKEND_URL}/api/jobs/{job_id}/video",
            headers=fwd_headers,
            stream=True,
            timeout=60,
        )
    except requests.RequestException as exc:
        return _backend_error(exc)

    passthrough = {}
    for h in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges", "Content-Disposition"):
        if h in resp.headers:
            passthrough[h] = resp.headers[h]

    def generate():
        try:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    yield chunk
        finally:
            resp.close()

    return Response(stream_with_context(generate()), status=resp.status_code, headers=passthrough)


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", os.getenv("FRONTEND_PORT", "5000")))
    app.run(host=host, port=port, debug=False, threaded=True)
