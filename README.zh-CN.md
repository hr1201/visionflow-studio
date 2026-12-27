# VisionFlow Studio

**可自托管的 AI 电影与录屏解说工作台。** 在同一个项目里编排分镜、审查隐私遮罩、制作解说，并保留每次发布的成片和续拍关系。

[English](README.md) · [Docker 快速启动](#docker-快速启动) · [本地开发](#本地开发) · [旧版迁移](#旧版迁移) · [n8n 桥接模板](integrations/n8n/README.md)

[![MIT](https://img.shields.io/badge/license-MIT-22D3EE)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB) ![React](https://img.shields.io/badge/React-19-149ECA) [![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)](docker/docker-compose.yml) [![Checks](https://img.shields.io/badge/checks-pytest%20%2B%20Vitest-F59E0B)](.github/workflows/ci.yml)

![项目空间中的电影长片与录屏解说项目](docs/screenshots/projects-hub.png)

## 从企划到成片

| 工作区 | 创作流程 |
| --- | --- |
| **电影长片** | 规划 4–90 秒的影片，逐幕调整主体、环境、动作、运镜、光影与声音。检查台词节拍，确认分镜后开拍，还可从已发布的母片继续拍摄。 |
| **录屏解说** | 按 3 MiB 分片上传录屏。核对模型标出的敏感区域，手动补画隐私框，选择马赛克、模糊或剪除区间。编辑分步口播和步骤角标后再压制。 |
| **全局资产库** | 跨项目复用角色定妆照与场景参考图。可将项目素材提升至全局，查看引用清单，了解哪些项目仍在使用待删素材。 |
| **零重复扣费防护** | 同一请求可使用原请求 ID 重放。恢复操作绑定界面上确认的任务版本和恢复模式。若上游提交结果不确定，系统会停下等待核查。首次生成未提交的幕次仍可能收费。 |

| 电影导演分镜 | 录屏隐私画布 |
| --- | --- |
| ![分幕时间线与六层导演指令](docs/screenshots/cinema-storyboard.png) | ![在录屏原片上审查隐私框](docs/screenshots/dubbing-privacy-canvas.png) |

界面默认使用简体中文，任务运行中可随时切换为英文。SSE 实时推送进度。新版成片就绪后，播放器会显示切换按钮，当前版本可继续播放。

![英文工作台](docs/screenshots/english-workspace.png)

## 架构

```mermaid
flowchart LR
  UI["React 19 · TypeScript"] <-->|REST · SSE · 媒体| API["FastAPI · :8000"]
  Bridge["可选 n8n 桥接"] -->|REST| API
  API <--> DB[("SQLite WAL")]
  API --> Worker["进程内任务执行器"]
  Worker <--> DB
  Worker --> Models["Gemini · 视频接口 · LLM · Edge TTS"]
  Worker --> Render["FFmpeg · FFprobe"]
  Render --> Files[("托管媒体")]
  Files --> API
```

FastAPI 通过同一端口提供前端页面和 API。只有开发和构建阶段需要 Node.js。模型服务可能需要单独开通账号，并按使用量收费。

## Docker 快速启动

在仓库根目录使用 Docker Compose。首次运行时复制配置模板。Compose 默认仅将端口映射到 **`127.0.0.1:8000`**，仅限本机访问。**在共享主机启动或修改端口映射以允许其他设备访问前，请先在 `.env` 中设置私密的 `VF_ACCESS_TOKEN`。** 口令留空时，任何能连接服务的人都能访问设置、提交生成任务和查看录屏原片。

```sh
cp .env.example .env
# 启动前请编辑 .env
docker compose -f docker/docker-compose.yml up -d --build
docker compose -f docker/docker-compose.yml ps
```

打开[工作台](http://127.0.0.1:8000)，也可查看[健康检查](http://127.0.0.1:8000/api/health)。进入**设置**配置并测试模型服务。第一次制片时，新建电影长片项目，输入剧本，点击 **AI 导演预演**。预演可能调用编剧服务。准备好使用视频额度后再确认开拍。

Compose 将 `docker/data/` 挂载至容器的 `/data`。请将该目录与私密配置一同备份。运行 `docker compose -f docker/docker-compose.yml down` 可停止服务。

## 环境配置

默认值见[环境变量模板](.env.example)。Compose 读取仓库根目录的 `.env`，本地运行时可在终端导出所需的环境变量。

| 环境变量 | 用途 |
| --- | --- |
| `VF_HOST`、`VF_PORT`、`VF_PUBLIC_BASE_URL`、`VF_ACCESS_TOKEN` | 服务地址与访问控制。远程访问时请使用 HTTPS。 |
| `VF_DATA_DIR`、`VF_WEB_DIST_DIR`、`VF_WORKER_CONCURRENCY` | 数据目录、前端构建目录和并发数。Compose 会指定容器内的两个目录。 |
| `VF_GEMINI_API_KEYS`、`VF_GEMINI_MODEL`、`VF_GEMINI_PROXIES` | 编剧与视觉模型的密钥池、模型名和代理。 |
| `VF_VIDEO_API_BASE`、`VF_VIDEO_API_KEY`、`VF_VIDEO_MODEL`、`VF_VIDEO_COOLDOWN_SEC` | 兼容视频接口与冷却时间。Docker 中请使用容器可访问的服务地址，回环地址仅指向容器自身。 |
| `VF_LLM_API_BASE`、`VF_LLM_API_KEY`、`VF_LLM_MODEL` | 备用对话与视觉模型。地址留空会复用视频服务凭据，独立地址需要单独配置密钥。 |
| `VF_TTS_BIN`、`VF_TTS_PROXY` | Edge TTS 可执行文件及可选代理。 |

**上传录屏前**，请确认有权将未打码的画面发送至所配置的分析服务。发布前请人工复核隐私框和最终成片。请妥善保管 `.env`、`secrets.json` 与数据备份。

## 本地开发

准备 Python 3.11+、Node.js 22、包含 FFprobe 的 FFmpeg，以及支持字幕语言的字体。在仓库根目录的 POSIX 终端中运行以下命令。

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e './backend[dev]'
npm --prefix web ci
npm --prefix web run build
export VF_DATA_DIR="$PWD/data" VF_WEB_DIST_DIR="$PWD/web/dist"
visionflow serve --host 127.0.0.1 --port 8000
```

开发前端时，在第二个终端运行 `npm --prefix web run dev`。Vite 会将 `/api` 请求转发到本地服务。可选的布局检查使用本机 Chrome、FFmpeg 生成的测试片段与模拟 API 事件。

```sh
pytest backend/tests -v
npm --prefix web run typecheck
npm --prefix web run test
npm --prefix web run build
npm --prefix web run test:layout
```

## 旧版迁移

1. 暂停旧版写入，停止工作台，备份旧目录和目标目录。为 `VF_DATA_DIR` 选择独立的空目录，并预留完整复制所需的空间。
2. 在已激活的本地虚拟环境中执行导入命令。条件允许时，将旧目录以只读方式挂载。

```sh
visionflow migrate-legacy --source-dir /var/lib/n8n/videos
```

3. 使用相同的目标目录重新启动工作台。核对母片与续篇的归组、独立录屏项目、待审查草稿，以及从 `_refs/` 导入的全局参考图。确认成片可播放并检查恢复模式后，再继续制作。验收完成前请保留旧目录。

迁移工具复制源数据，保留续拍关系、恢复断点和幂等录取记录。导入的数据可能包含敏感信息。若需回退，请停止工作台并重新启用旧版，或还原目标目录的备份。

[MIT 许可证](LICENSE) · © 2026 VisionFlow Studio Contributors
