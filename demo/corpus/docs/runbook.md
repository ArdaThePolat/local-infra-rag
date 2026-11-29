# Runbook

## Jobs stuck in PENDING

Check the dead-letter queue depth first. If it is above zero, the worker failed the
message five times.

### Redrive the dead-letter queue

1. Fix the cause (look at the worker logs for the job id).
2. Start a redrive back to the source queue:
   `aws sqs start-message-move-task --source-arn <dlq-arn>`
3. Watch the jobs move from `PENDING` to `DONE`.

## Scale the worker by hand

KEDA owns the replica count. To pin it during an incident, pause the ScaledObject:
`kubectl annotate scaledobject pixelpost-worker autoscaling.keda.sh/paused-replicas=10`
and remove the annotation afterwards.

## Rotate nothing

The service uses IAM roles; there are no long-lived keys to rotate.
