from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import uvicorn

from visionflow.api.app import create_app
from visionflow.config import load_config
from visionflow.migrate import migrate_legacy_data


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = int(args.port)
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir).resolve()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    cfg = load_config()
    cfg.ensure_dirs()
    checks = {
        "python": sys.version.split()[0],
        "ffmpeg": shutil.which("ffmpeg") or "MISSING",
        "ffprobe": shutil.which("ffprobe") or "MISSING",
        "edge_tts": shutil.which(cfg.env_tts_bin) or "python-module",
        "data_dir": str(cfg.data_dir),
        "web_dist": str(cfg.web_dist_dir) if cfg.web_dist_dir else "not-built",
    }
    print(json.dumps({"ok": checks["ffmpeg"] != "MISSING" and checks["ffprobe"] != "MISSING", "checks": checks}, indent=2))
    return 0 if (checks["ffmpeg"] != "MISSING" and checks["ffprobe"] != "MISSING") else 1


def _cmd_migrate(args: argparse.Namespace) -> int:
    cfg = load_config()
    target = Path(args.data_dir).resolve() if args.data_dir else cfg.data_dir
    report = migrate_legacy_data(Path(args.source_dir), target)
    print(json.dumps({"ok": True, "migrated": report, "target_data_dir": str(target)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="visionflow", description="VisionFlow Studio CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the standalone VisionFlow Studio server")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--data-dir", default=None)
    p_serve.set_defaults(func=_cmd_serve)

    p_doc = sub.add_parser("doctor", help="Check runtime dependencies (FFmpeg, FFprobe, data dir)")
    p_doc.set_defaults(func=_cmd_doctor)

    p_mig = sub.add_parser("migrate-legacy", help="Read-only lossless migration from legacy VisionFlow folder")
    p_mig.add_argument("--source-dir", required=True, help="Path to legacy videos directory (never modified)")
    p_mig.add_argument("--data-dir", default=None, help="Target VisionFlow Studio data directory")
    p_mig.set_defaults(func=_cmd_migrate)

    parsed = parser.parse_args(argv)
    raise SystemExit(parsed.func(parsed))


if __name__ == "__main__":
    main()
