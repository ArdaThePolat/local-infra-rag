module "jobs_queue" {
  source                     = "../../modules/queue"
  name                       = "pixelpost-dev-jobs"
  visibility_timeout_seconds = 60
}

resource "aws_s3_bucket" "uploads" {
  bucket = "pixelpost-dev-uploads"
}

# Dev keeps originals for 7 days only.
resource "aws_s3_bucket_lifecycle_configuration" "uploads" {
  bucket = aws_s3_bucket.uploads.id

  rule {
    id     = "expire-originals"
    status = "Enabled"
    filter {
      prefix = "originals/"
    }
    expiration {
      days = 7
    }
  }
}

resource "aws_dynamodb_table" "jobs" {
  name         = "pixelpost-dev-jobs"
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
}
