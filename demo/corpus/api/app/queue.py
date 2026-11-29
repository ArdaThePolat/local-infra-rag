"""Send render jobs to the jobs queue."""

import json
import time

import boto3
from botocore.exceptions import ClientError

from .errors import QueueUnavailable

_sqs = boto3.client("sqs")


def send_job(queue_url: str, job_id: str, key: str, retries: int = 3) -> None:
    """Send one job. Retries with exponential backoff (0.2s, 0.4s, ...) and raises
    QueueUnavailable, which the API turns into a 503 with Retry-After, when all attempts fail."""
    body = json.dumps({"job_id": job_id, "key": key})
    for attempt in range(retries):
        try:
            _sqs.send_message(QueueUrl=queue_url, MessageBody=body)
            return
        except ClientError:
            if attempt == retries - 1:
                raise QueueUnavailable(job_id)
            time.sleep(0.2 * 2**attempt)
