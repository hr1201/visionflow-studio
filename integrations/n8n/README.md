# VisionFlow Studio bridge for n8n

The included [workflow](visionflow_bridge_template.json) is inactive and read-only. Run it manually to check the service and list active projects. It makes no generation requests.

1. Start VisionFlow using the [Docker quickstart](../../README.md#docker-quickstart). Join the n8n container to the same Compose network so it can resolve the service name `visionflow`.
2. In n8n, import the JSON file as a workflow. Keep it inactive while testing.
3. If `VF_ACCESS_TOKEN` is set, open **Active projects** and choose **Generic Credential Type → Header Auth**. Store the header name `Authorization` and the value `Bearer <your token>` in the n8n credential store. Never put the token in the workflow JSON or URL.
4. Execute the workflow. **Check health** calls `GET http://visionflow:8000/api/health` and returns `ok` and `version`. **Active projects** calls `GET http://visionflow:8000/api/projects?status=active` and returns an `items` array. An empty array is a successful first run.

To process each project separately, add a **Split Out** node on `items`. A trusted trigger can replace the manual trigger. Limit retention of execution data because titles and descriptions may contain private content.

If you add a production action, keep one lowercase UUID v4 `request_id` per intended submission and reuse the identical body for retries. For recovery, fetch the job first, check `can_resume`, and require explicit confirmation of its current `state_revision` and `resume_mode`. Stop on a conflict and review the job again.
