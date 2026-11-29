variable "name" {
  type        = string
  description = "Queue name; the dead-letter queue is <name>-dlq"
}

variable "visibility_timeout_seconds" {
  type    = number
  default = 60
}

variable "max_receive_count" {
  type        = number
  default     = 5
  description = "Receives before a message moves to the dead-letter queue"
}

variable "dlq_retention_seconds" {
  type    = number
  default = 1209600 # 14 days, the SQS maximum
}
