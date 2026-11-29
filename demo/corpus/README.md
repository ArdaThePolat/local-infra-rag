# pixelpost

pixelpost is a fictional thumbnail service used as the demo corpus for local-infra-rag.
Clients upload an image to the API; a worker makes thumbnails and stores them in S3.

| Folder | What it holds |
|---|---|
| `api/` | FastAPI service: upload, status, download |
| `worker/` | Queue consumer that renders thumbnails |
| `infra/terraform/` | Queue, bucket and table, per environment |
| `deploy/k8s/` | Kustomize manifests for the worker, with KEDA autoscaling |
| `docs/` | Architecture, configuration and runbook |
