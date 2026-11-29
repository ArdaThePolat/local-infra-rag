"""API errors and how they map to HTTP responses."""


class PixelpostError(Exception):
    status = 500
    code = "internal_error"


class UploadTooLarge(PixelpostError):
    status = 413
    code = "upload_too_large"


class UnsupportedImage(PixelpostError):
    status = 415
    code = "unsupported_image"


class QueueUnavailable(PixelpostError):
    """The jobs queue rejected every send attempt. Clients should retry later."""

    status = 503
    code = "queue_unavailable"
    retry_after_s = 5


class JobNotFound(PixelpostError):
    status = 404
    code = "job_not_found"
