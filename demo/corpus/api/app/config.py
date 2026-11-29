"""Settings for the pixelpost API, read from PIXELPOST_* environment variables."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    queue_url: str
    bucket: str
    table: str = "pixelpost-jobs"
    max_upload_mb: int = 20
    send_retries: int = 3


def load_settings() -> Settings:
    return Settings(
        queue_url=os.environ["PIXELPOST_QUEUE_URL"],
        bucket=os.environ["PIXELPOST_BUCKET"],
        table=os.environ.get("PIXELPOST_TABLE", "pixelpost-jobs"),
        max_upload_mb=int(os.environ.get("PIXELPOST_MAX_UPLOAD_MB", "20")),
        send_retries=int(os.environ.get("PIXELPOST_SEND_RETRIES", "3")),
    )
