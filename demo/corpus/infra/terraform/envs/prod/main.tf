module "jobs_queue" {
  source                     = "../../modules/queue"
  name                       = "pixelpost-prod-jobs"
  visibility_timeout_seconds = 180
}

resource "aws_s3_bucket" "uploads" {
  bucket = "pixelpost-prod-uploads"
}

resource "aws_s3_bucket_versioning" "uploads" {
  bucket = aws_s3_bucket.uploads.id
  versioning_configuration {
    status = "Enabled"
  }
}

# Prod keeps originals for 30 days, then moves thumbnails to infrequent access after 60.
resource "aws_s3_bucket_lifecycle_configuration" "uploads" {
  bucket = aws_s3_bucket.uploads.id

  rule {
    id     = "expire-originals"
    status = "Enabled"
    filter {
      prefix = "originals/"
    }
    expiration {
      days = 30
    }
  }

  rule {
    id     = "thumbnails-to-ia"
    status = "Enabled"
    filter {
      prefix = "thumbnails/"
    }
    transition {
      days          = 60
      storage_class = "STANDARD_IA"
    }
  }
}

resource "aws_dynamodb_table" "jobs" {
  name         = "pixelpost-prod-jobs"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "job_id"

  attribute {
    name = "job_id"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }

  point_in_time_recovery {
    enabled = true
  }
}
