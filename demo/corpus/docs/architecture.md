# Architecture

## Request flow

1. The client calls `POST /v1/thumbnails` with an image (multipart).
2. The API stores the original in the uploads bucket under `originals/{job_id}`,
   writes a `PENDING` row to the jobs table, and sends a message to the jobs queue.
3. A worker pod receives the message, renders every size in `THUMBNAIL_SIZES`, writes
   them to `thumbnails/{job_id}/{size}.webp`, and marks the row `DONE`.
4. The client polls `GET /v1/thumbnails/{job_id}` until the status is `DONE` or `FAILED`.

## Failure handling

A message that fails processing becomes visible again after the visibility timeout.
After the maximum receive count it moves to the dead-letter queue, and the job stays
`PENDING` until someone redrives it (see the runbook).

## Why a queue

Rendering is CPU-heavy and bursty. The queue decouples upload latency from rendering,
and the worker count follows the queue depth through KEDA.
