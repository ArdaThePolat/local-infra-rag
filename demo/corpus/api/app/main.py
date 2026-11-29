"""pixelpost HTTP API."""

import uuid

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from . import storage
from .config import load_settings
from .errors import JobNotFound, PixelpostError, UnsupportedImage, UploadTooLarge
from .queue import send_job

app = FastAPI(title="pixelpost")
settings = load_settings()
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@app.exception_handler(PixelpostError)
async def handle_error(_, exc: PixelpostError):
    headers = {"Retry-After": str(exc.retry_after_s)} if hasattr(exc, "retry_after_s") else None
    return JSONResponse({"error": exc.code}, status_code=exc.status, headers=headers)


@app.post("/v1/thumbnails", status_code=202)
async def create_thumbnail(file: UploadFile = File(...)):
    """Accept an upload and queue a render job. Returns the job id."""
    if file.content_type not in ALLOWED_TYPES:
        raise UnsupportedImage()
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise UploadTooLarge()
    job_id = uuid.uuid4().hex
    key = f"originals/{job_id}"
    storage.put_original(settings.bucket, key, data)
    storage.create_job(settings.table, job_id, status="PENDING")
    send_job(settings.queue_url, job_id, key, retries=settings.send_retries)
    return {"job_id": job_id, "status": "PENDING"}


@app.get("/v1/thumbnails/{job_id}")
async def get_thumbnail(job_id: str):
    """Job status, plus signed download URLs once the status is DONE."""
    job = storage.get_job(settings.table, job_id)
    if job is None:
        raise JobNotFound()
    if job["status"] != "DONE":
        return {"job_id": job_id, "status": job["status"]}
    return {"job_id": job_id, "status": "DONE", "urls": storage.signed_urls(settings.bucket, job_id)}


@app.get("/healthz")
async def healthz():
    return {"ok": True}
