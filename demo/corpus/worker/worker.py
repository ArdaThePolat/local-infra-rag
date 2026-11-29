"""pixelpost worker: consume render jobs and write thumbnails."""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import boto3
from PIL import Image

SIZES = [int(s) for s in os.environ.get("THUMBNAIL_SIZES", "128,256,512").split(",")]
CONCURRENCY = int(os.environ.get("WORKER_CONCURRENCY", "4"))
QUEUE_URL = os.environ["PIXELPOST_QUEUE_URL"]
VISIBILITY_EXTENSION_S = 120

sqs = boto3.client("sqs")
s3 = boto3.client("s3")


def render(bucket: str, job_id: str, key: str) -> None:
    """Render every configured size as WebP, longest side = size, aspect ratio kept."""
    src = s3.get_object(Bucket=bucket, Key=key)["Body"]
    img = Image.open(src)
    for size in SIZES:
        thumb = img.copy()
        thumb.thumbnail((size, size))
        out = f"/tmp/{job_id}-{size}.webp"
        thumb.save(out, "WEBP", quality=82)
        s3.upload_file(out, bucket, f"thumbnails/{job_id}/{size}.webp")


def handle(message: dict, bucket: str) -> None:
    body = json.loads(message["Body"])
    # Big images can take longer than the queue's visibility timeout; extend it first.
    sqs.change_message_visibility(
        QueueUrl=QUEUE_URL, ReceiptHandle=message["ReceiptHandle"], VisibilityTimeout=VISIBILITY_EXTENSION_S
    )
    render(bucket, body["job_id"], body["key"])
    sqs.delete_message(QueueUrl=QUEUE_URL, ReceiptHandle=message["ReceiptHandle"])


def main() -> None:
    bucket = os.environ["PIXELPOST_BUCKET"]
    with ThreadPoolExecutor(CONCURRENCY) as pool:
        while True:
            resp = sqs.receive_message(QueueUrl=QUEUE_URL, MaxNumberOfMessages=CONCURRENCY, WaitTimeSeconds=20)
            for m in resp.get("Messages", []):
                pool.submit(handle, m, bucket)


if __name__ == "__main__":
    main()
