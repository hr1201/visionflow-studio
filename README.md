# VisionFlow Studio

**A self-hosted workspace for directing AI films and narrating screen recordings.** Plan a sequence, review each shot or privacy mask, and keep every release with its project.

[简体中文](README.zh-CN.md) · [Docker quickstart](#docker-quickstart) · [Local development](#local-development) · [Legacy import](#legacy-import) · [n8n bridge](integrations/n8n/README.md)

[![MIT](https://img.shields.io/badge/license-MIT-22D3EE)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB) ![React](https://img.shields.io/badge/React-19-149ECA) [![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)](docker/docker-compose.yml) [![Checks](https://img.shields.io/badge/checks-pytest%20%2B%20Vitest-F59E0B)](.github/workflows/ci.yml)

![Projects Hub with film and screen recording projects](docs/screenshots/projects-hub.png)

## From brief to release

| Workspace | What you can do |
| --- | --- |
| **Cinema** | Plan 4–90 second films. Edit subject, environment, action, camera, lighting and sound for each reel. Check dialogue timing, approve the storyboard and extend a film from its published version. |
| **Screen Dubbing** | Upload a recording in 3 MiB chunks. Review suggested sensitive areas, draw masks, choose blur, mosaic or cuts, then edit narration and step labels before rendering. |
| **Global Assets** | Reuse character and scene references across projects. Promote a local reference, inspect its usage and see which projects prevent deletion. |
| **Zero-Duplicate-Billing safeguards** | Replay an identical request with its original ID. Recovery binds to the displayed job revision and mode. Uncertain submissions stop for review. Generating previously unsubmitted reels can still incur charges. |

| Cinema storyboard | Screen Dubbing privacy canvas |
| --- | --- |
| ![Reel timeline and direction layers](docs/screenshots/cinema-storyboard.png) | ![Reviewing a mask on a source recording](docs/screenshots/dubbing-privacy-canvas.png) |

Switch between Simplified Chinese and English while a job runs. Progress arrives over SSE. A new output appears as a switch button, so the current video keeps playing until you choose to switch.

![English workspace](docs/screenshots/english-workspace.png)

## Architecture

```mermaid
flowchart LR
  UI["React 19 · TypeScript"] <-->|REST · SSE · media| API["FastAPI · :8000"]
  Bridge["Optional n8n bridge"] -->|REST| API
  API <--> DB[("SQLite WAL")]
  API --> Worker["In-process worker"]
  Worker <--> DB
  Worker --> Models["Gemini · Video API · LLM · Edge TTS"]
  Worker --> Render["FFmpeg · FFprobe"]
  Render --> Files[("Managed media")]
  Files --> API
```

FastAPI serves the built UI and API on one port. Node.js is only needed for development and builds. Model services may require separate accounts and charge for usage.

## Docker quickstart

Run from the repository root with Docker Compose. Copy the example once. Compose publishes **`127.0.0.1:8000`** by default, so only the local host can connect. **Set a private `VF_ACCESS_TOKEN` in `.env` before using a shared host or changing the port mapping to allow network access.** An empty token allows unauthenticated access to settings, generation and original recordings.

```sh
cp .env.example .env
# Edit .env before starting.
docker compose -f docker/docker-compose.yml up -d --build
docker compose -f docker/docker-compose.yml ps
```

Open [Studio](http://127.0.0.1:8000) and check [health](http://127.0.0.1:8000/api/health). Choose **Settings** to configure and test providers. For a first film, create a Cinema project, enter a script and choose **AI storyboard preview**. Preview can call the writer. Only confirm a shoot when you are ready to spend video credits.

Compose stores state in `docker/data/`, mounted at `/data`. Back up this directory together with your private configuration. Stop the stack with `docker compose -f docker/docker-compose.yml down`.

## Configuration

See [the environment template](.env.example) for defaults. Compose reads the root `.env`. For local runs, export overrides in your shell.

| Variables | Purpose |
| --- | --- |
| `VF_HOST`, `VF_PORT`, `VF_PUBLIC_BASE_URL`, `VF_ACCESS_TOKEN` | Service address and access control. Use HTTPS for remote access. |
| `VF_DATA_DIR`, `VF_WEB_DIST_DIR`, `VF_WORKER_CONCURRENCY` | Storage, built UI and worker capacity. Compose sets both container paths. |
| `VF_GEMINI_API_KEYS`, `VF_GEMINI_MODEL`, `VF_GEMINI_PROXIES` | Writer and vision pool. |
| `VF_VIDEO_API_BASE`, `VF_VIDEO_API_KEY`, `VF_VIDEO_MODEL`, `VF_VIDEO_COOLDOWN_SEC` | Compatible video endpoint and cooldown. In Docker, use a URL reachable from the container. Loopback refers to the container itself. |
| `VF_LLM_API_BASE`, `VF_LLM_API_KEY`, `VF_LLM_MODEL` | Fallback chat and vision. A blank base reuses video credentials. An independent base needs its own key. |
| `VF_TTS_BIN`, `VF_TTS_PROXY` | Edge TTS executable and optional proxy. |

**Before uploading a screen recording**, confirm you can share unredacted frames with the configured analysis service. Review the masks and the rendered video before distribution. Keep `.env`, `secrets.json` and data backups private.

## Local development

Use Python 3.11+, Node.js 22, FFmpeg with FFprobe, and fonts for your subtitle languages. Run these commands in a POSIX shell from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e './backend[dev]'
npm --prefix web ci
npm --prefix web run build
export VF_DATA_DIR="$PWD/data" VF_WEB_DIST_DIR="$PWD/web/dist"
visionflow serve --host 127.0.0.1 --port 8000
```

For hot reload, run `npm --prefix web run dev` in a second terminal. Vite proxies `/api` to the local service. The optional layout check uses installed Chrome and a generated FFmpeg clip with simulated API events.

```sh
pytest backend/tests -v
npm --prefix web run typecheck
npm --prefix web run test
npm --prefix web run build
npm --prefix web run test:layout
```

## Legacy import

1. Stop writes to the old installation and stop Studio. Back up the legacy directory and the destination. Choose a separate, empty `VF_DATA_DIR` with enough space for a copy.
2. In the activated local environment, run the importer with your legacy directory mounted read-only if possible.

```sh
visionflow migrate-legacy --source-dir /var/lib/n8n/videos
```

3. Restart Studio with the same destination. Compare film families, individual dubbing projects, review drafts and global references from `_refs/`. Check playback and recovery modes before resuming work. Keep the original directory until verification is complete.

The importer copies the source and preserves job lineage, recovery checkpoints and admission records. Treat the imported data as sensitive. To roll back, stop Studio and return to the original installation or restore the destination backup.

[MIT License](LICENSE) · © 2026 VisionFlow Studio Contributors
