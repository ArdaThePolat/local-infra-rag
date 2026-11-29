# Configuration

The API reads its settings from environment variables (see `api/app/config.py`).

| Variable | Default | Meaning |
|---|---|---|
| `PIXELPOST_QUEUE_URL` | none (required) | URL of the jobs queue |
| `PIXELPOST_BUCKET` | none (required) | Uploads bucket |
| `PIXELPOST_TABLE` | `pixelpost-jobs` | Jobs table name |
| `PIXELPOST_MAX_UPLOAD_MB` | `20` | Largest accepted upload |
| `PIXELPOST_SEND_RETRIES` | `3` | Attempts to send a job before returning 503 |

The worker reads `THUMBNAIL_SIZES` (default `128,256,512`) and `WORKER_CONCURRENCY`
(default `4`).
