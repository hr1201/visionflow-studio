from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from visionflow.db.database import (
    Database,
    is_asset_media_accessible,
    is_screen_dub_output_verified,
    is_screen_dub_project_cover_verified,
    is_screen_dub_thumbnail_verified,
    new_id,
    record_screen_dub_publication,
    utc_now_iso,
    verify_screen_dub_output,
)
from visionflow.dubbing.vision_analyzer import dub_plan_matches_source_probe, probe_av_streams_cached
from visionflow.media.thumbnails import safe_resolve_under

DEFAULT_PROJECT_SETTINGS: dict[str, Any] = {
    "aspect_ratio": "16:9",
    "director_preset": "auto",
    "style_bible": "",
    "protagonist": "",
    "voice": "zh-CN-XiaoxiaoNeural",
    "locale": "zh-CN",
}

RUNNING_JOB_STATUSES = ("queued", "scripting", "imaging", "videoing", "rendering")


def _jloads(raw: str | None, fallback: Any) -> Any:
    if raw is None:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _parse_shots_column(raw: Any) -> tuple[list[dict[str, Any]], bool]:
    """P0-R8-02: Distinguish legitimate empty checkpoints from corrupt/truncated JSON or non-list structures."""
    if raw is None:
        return [], False
    if not isinstance(raw, str):
        return [], True
    s = raw.strip()
    if not s:
        return [], True
    try:
        parsed = json.loads(s)
    except Exception:
        return [], True
    if not isinstance(parsed, list):
        return [], True
    if any(not isinstance(item, dict) for item in parsed):
        return [item for item in parsed if isinstance(item, dict)], True
    return parsed, False


def _parse_dict_column(raw: Any, *, allow_none: bool = False) -> tuple[dict[str, Any] | None, bool]:
    if raw is None:
        return (None, False) if allow_none else ({}, False)
    if not isinstance(raw, str):
        return (None, True) if allow_none else ({}, True)
    s = raw.strip()
    if not s:
        return (None, True) if allow_none else ({}, True)
    try:
        parsed = json.loads(s)
    except Exception:
        return (None, True) if allow_none else ({}, True)
    if parsed is None and allow_none:
        return None, False
    if not isinstance(parsed, dict):
        return (None, True) if allow_none else ({}, True)
    return parsed, False


def _jdumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class Repository:
    def __init__(self, db: Database, *, data_dir: Path | None = None) -> None:
        self.db = db
        self.data_dir = Path(data_dir).resolve() if data_dir is not None else None

    # ---------- Sessions ----------

    def create_session(
        self,
        session_id: str,
        *,
        expires_at: str | None = None,
        token_fingerprint: str | None = None,
    ) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO sessions(session_id, created_at, expires_at, token_fingerprint, revoked_at) VALUES (?, ?, ?, ?, NULL)",
                (session_id, utc_now_iso(), expires_at, token_fingerprint),
            )

    def is_session_valid(self, session_id: str, *, expected_token_fingerprint: str | None = None) -> bool:
        if not session_id:
            return False
        now = utc_now_iso()
        with self.db.read() as conn:
            row = conn.execute(
                "SELECT revoked_at, expires_at, token_fingerprint FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None or row["revoked_at"] is not None:
                return False
            if row["expires_at"] is not None and str(row["expires_at"]) <= now:
                return False
            if expected_token_fingerprint is not None and row["token_fingerprint"] != expected_token_fingerprint:
                return False
            return True

    def revoke_session(self, session_id: str) -> bool:
        if not session_id:
            return False
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE sessions SET revoked_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                (utc_now_iso(), session_id),
            )
            return cur.rowcount > 0

    # ---------- Projects ----------

    def _project_from_row(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        pid = row["id"]
        counts = {"total_jobs": 0, "running_jobs": 0, "done_jobs": 0, "failed_jobs": 0}
        for r in conn.execute("SELECT status, COUNT(*) AS c FROM jobs WHERE project_id = ? GROUP BY status", (pid,)):
            st = str(r["status"])
            cnt = int(r["c"])
            counts["total_jobs"] += cnt
            if st in RUNNING_JOB_STATUSES:
                counts["running_jobs"] += cnt
            elif st == "done":
                counts["done_jobs"] += cnt
            elif st == "failed":
                counts["failed_jobs"] += cnt

        cover_id = row["cover_asset_id"]
        if row["type"] == "screen_dub" and cover_id is not None:
            if not is_screen_dub_project_cover_verified(
                conn,
                project_id=pid,
                cover_asset_id=cover_id,
                data_dir=self.data_dir,
                use_cache=True,
            ):
                cover_id = None
        cover_url = f"/api/media/{cover_id}" if cover_id else None
        raw_defaults = _jloads(row["default_settings_json"], {})
        merged_defaults = {**DEFAULT_PROJECT_SETTINGS, **(raw_defaults if isinstance(raw_defaults, dict) else {})}
        return {
            "id": pid,
            "type": row["type"],
            "title": row["title"],
            "description": row["description"],
            "status": row["status"],
            "cover_asset_id": cover_id,
            "cover_url": cover_url,
            "default_settings": merged_defaults,
            "counts": counts,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_project(
        self,
        *,
        project_type: str,
        title: str,
        description: str = "",
        default_settings: dict[str, Any] | None = None,
        project_id: str | None = None,
        status: str = "active",
        cover_asset_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        pid = project_id or new_id("prj")
        now = created_at or utc_now_iso()
        merged = {**DEFAULT_PROJECT_SETTINGS, **(default_settings or {})}
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO projects(
                    id, type, title, description, status, cover_asset_id,
                    default_settings_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, project_type, title, description, status, cover_asset_id, _jdumps(merged), now, now),
            )
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
            assert row is not None
            return self._project_from_row(conn, row)

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self.db.read() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            return self._project_from_row(conn, row) if row is not None else None

    def list_projects(
        self,
        *,
        project_type: str | None = None,
        status: str | None = "active",
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if project_type:
            clauses.append("type = ?")
            params.append(project_type)
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if q:
            clauses.append("(LOWER(title) LIKE ? OR LOWER(description) LIKE ?)")
            needle = f"%{q.lower()}%"
            params.extend([needle, needle])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM projects {where} ORDER BY created_at DESC, id DESC"
        with self.db.read() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._project_from_row(conn, r) for r in rows]

    def update_project(self, project_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if row is None:
                return None
            title = patch["title"] if "title" in patch else row["title"]
            description = patch["description"] if "description" in patch else row["description"]
            status = patch["status"] if "status" in patch else row["status"]
            cover_id = patch["cover_asset_id"] if "cover_asset_id" in patch else row["cover_asset_id"]
            raw_defaults = _jloads(row["default_settings_json"], {})
            defaults = {**DEFAULT_PROJECT_SETTINGS, **(raw_defaults if isinstance(raw_defaults, dict) else {})}
            if isinstance(patch.get("default_settings"), dict):
                defaults.update(patch["default_settings"])
            now = utc_now_iso()
            conn.execute(
                """
                UPDATE projects
                SET title = ?, description = ?, status = ?, cover_asset_id = ?,
                    default_settings_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, description, status, cover_id, _jdumps(defaults), now, project_id),
            )
            updated = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            assert updated is not None
            return self._project_from_row(conn, updated)

    def running_job_ids_for_project(self, project_id: str, conn: sqlite3.Connection | None = None) -> list[str]:
        placeholders = ",".join("?" for _ in RUNNING_JOB_STATUSES)
        sql = f"SELECT id FROM jobs WHERE project_id = ? AND status IN ({placeholders}) ORDER BY created_at DESC, id DESC"
        if conn is not None:
            return [str(r["id"]) for r in conn.execute(sql, (project_id, *RUNNING_JOB_STATUSES)).fetchall()]
        with self.db.read() as c:
            return [str(r["id"]) for r in c.execute(sql, (project_id, *RUNNING_JOB_STATUSES)).fetchall()]

    def delete_project_record(self, project_id: str, conn: sqlite3.Connection) -> bool:
        cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        return cur.rowcount > 0

    # ---------- Assets ----------

    def find_asset_references(self, asset_id: str, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        """Collect all active/protected references to `asset_id` grouped by project."""
        by_project: dict[str, dict[str, Any]] = {}

        def _bucket(pid: str, ptitle: str) -> dict[str, Any]:
            if pid not in by_project:
                by_project[pid] = {
                    "project_id": pid,
                    "project_title": ptitle,
                    "job_ids": [],
                    "storyboard_ids": [],
                    "is_cover": False,
                }
            return by_project[pid]

        # 1. Non-archived project covers
        for r in conn.execute(
            "SELECT id, title FROM projects WHERE cover_asset_id = ? AND status != 'archived'",
            (asset_id,),
        ).fetchall():
            _bucket(r["id"], r["title"])["is_cover"] = True

        # 2. Approved storyboards (or draft storyboards on non-archived projects)
        for r in conn.execute(
            """
            SELECT s.id AS sid, s.status AS sstatus, s.settings_json, p.id AS pid, p.title AS ptitle, p.status AS pstatus
            FROM storyboards s
            JOIN projects p ON p.id = s.project_id
            """,
        ).fetchall():
            st_raw = _jloads(r["settings_json"], {})
            st = st_raw if isinstance(st_raw, dict) else {}
            if st.get("character_asset_id") == asset_id or st.get("scene_asset_id") == asset_id:
                if r["sstatus"] == "approved" or (r["sstatus"] == "draft" and r["pstatus"] != "archived"):
                    b = _bucket(r["pid"], r["ptitle"])
                    if r["sid"] not in b["storyboard_ids"]:
                        b["storyboard_ids"].append(r["sid"])

        # 3. Jobs (output/preview/source/character/scene references on active or retained jobs)
        for r in conn.execute(
            """
            SELECT j.id AS jid, j.status AS jstatus, j.output_asset_id, j.preview_asset_id,
                   j.spec_json, j.dub_plan_json, p.id AS pid, p.title AS ptitle, p.status AS pstatus
            FROM jobs j
            JOIN projects p ON p.id = j.project_id
            """,
        ).fetchall():
            spec_raw = _jloads(r["spec_json"], {})
            spec = spec_raw if isinstance(spec_raw, dict) else {}
            spec_settings = spec.get("settings") if isinstance(spec.get("settings"), dict) else {}
            dub_raw = _jloads(r["dub_plan_json"], {})
            dub = dub_raw if isinstance(dub_raw, dict) else {}
            refs_output = r["output_asset_id"] == asset_id or r["preview_asset_id"] == asset_id
            # P1-13: protect dubbing source_asset_id BEFORE analysis creates dub_plan as well as after!
            refs_source = dub.get("source_asset_id") == asset_id or spec.get("source_asset_id") == asset_id
            # P1-13: check both spec.settings.* (authoritative Cinema structure) and top-level spec.*
            refs_input = (
                spec.get("character_asset_id") == asset_id
                or spec.get("scene_asset_id") == asset_id
                or spec_settings.get("character_asset_id") == asset_id
                or spec_settings.get("scene_asset_id") == asset_id
            )
            is_protected = (
                refs_output
                or refs_source
                or (refs_input and (r["jstatus"] in RUNNING_JOB_STATUSES or r["pstatus"] != "archived"))
            )
            if is_protected:
                b = _bucket(r["pid"], r["ptitle"])
                if r["jid"] not in b["job_ids"]:
                    b["job_ids"].append(r["jid"])

        # 4. Unresolved publish jobs referencing this pinned source release asset
        for r in conn.execute(
            """
            SELECT pj.source_job_id AS jid, p.id AS pid, p.title AS ptitle
            FROM publish_jobs pj
            JOIN projects p ON p.id = pj.project_id
            WHERE pj.source_asset_id = ?
              AND pj.status IN ('queued','preparing','uploading','submitting','needs_reconciliation')
            """,
            (asset_id,),
        ).fetchall():
            b = _bucket(r["pid"], r["ptitle"])
            if r["jid"] not in b["job_ids"]:
                b["job_ids"].append(r["jid"])

        return list(by_project.values())

    def _asset_from_row(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        aid = row["id"]
        pid = row["project_id"]
        refs = self.find_asset_references(aid, conn)
        return {
            "id": aid,
            "project_id": pid,
            "scope": "global" if pid is None else "project",
            "kind": row["kind"],
            "role": row["role"],
            "name": row["name"],
            "url": f"/api/media/{aid}",
            "size_bytes": int(row["size_bytes"]),
            "width": int(row["width"]) if row["width"] is not None else None,
            "height": int(row["height"]) if row["height"] is not None else None,
            "duration_sec": float(row["duration_sec"]) if row["duration_sec"] is not None else None,
            "usage_count": len(refs),
            "created_at": row["created_at"],
        }

    def create_asset(
        self,
        *,
        asset_id: str | None = None,
        project_id: str | None,
        kind: str,
        role: str,
        name: str,
        mime_type: str,
        rel_path: str,
        sha256: str,
        size_bytes: int,
        width: int | None = None,
        height: int | None = None,
        duration_sec: float | None = None,
        derived_from_asset_id: str | None = None,
        created_at: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        prefix = "ref" if kind in ("character_ref", "scene_ref") else "ast"
        aid = asset_id or new_id(prefix)
        now = created_at or utc_now_iso()

        def _do(c: sqlite3.Connection) -> dict[str, Any]:
            c.execute(
                """
                INSERT INTO assets(
                    id, project_id, kind, role, name, mime_type, rel_path, sha256,
                    size_bytes, width, height, duration_sec, derived_from_asset_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid, project_id, kind, role, name, mime_type, rel_path, sha256,
                    size_bytes, width, height, duration_sec, derived_from_asset_id, now,
                ),
            )
            row = c.execute("SELECT * FROM assets WHERE id = ?", (aid,)).fetchone()
            assert row is not None
            return self._asset_from_row(c, row)

        if conn is not None:
            return _do(conn)
        with self.db.transaction() as c:
            return _do(c)

    def get_asset_row(self, asset_id: str, conn: sqlite3.Connection | None = None) -> dict[str, Any] | None:
        def _do(c: sqlite3.Connection) -> dict[str, Any] | None:
            row = c.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            return dict(row) if row is not None else None

        if conn is not None:
            return _do(conn)
        with self.db.read() as c:
            return _do(c)

    def get_asset(self, asset_id: str) -> dict[str, Any] | None:
        with self.db.read() as conn:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if row is None or not is_asset_media_accessible(conn, row, data_dir=self.data_dir, use_cache=True):
                return None
            return self._asset_from_row(conn, row)

    def list_assets(
        self,
        *,
        scope: str | None = None,
        project_id: str | None = None,
        role: str | None = None,
        kind: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        elif scope == "global":
            clauses.append("project_id IS NULL")
        if role:
            clauses.append("role = ?")
            params.append(role)
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if q:
            clauses.append("LOWER(name) LIKE ?")
            params.append(f"%{q.lower()}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM assets {where} ORDER BY created_at DESC, id DESC"
        with self.db.read() as conn:
            return [
                self._asset_from_row(conn, r)
                for r in conn.execute(sql, params).fetchall()
                if is_asset_media_accessible(conn, r, data_dir=self.data_dir, use_cache=True)
            ]

    def rename_asset(self, asset_id: str, name: str) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            cur = conn.execute("UPDATE assets SET name = ? WHERE id = ?", (name, asset_id))
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            assert row is not None
            return self._asset_from_row(conn, row)

    def promote_asset(self, asset_id: str, *, new_rel_path: str | None = None) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if row is None:
                return None
            if new_rel_path is not None:
                conn.execute("UPDATE assets SET project_id = NULL, rel_path = ? WHERE id = ?", (new_rel_path, asset_id))
            else:
                conn.execute("UPDATE assets SET project_id = NULL WHERE id = ?", (asset_id,))
            updated = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            assert updated is not None
            return self._asset_from_row(conn, updated)

    # ---------- Storyboards ----------

    def _storyboard_from_row(self, row: sqlite3.Row) -> dict[str, Any]:
        # P1-R11-01: Strictly validate nested storyboard reel_plan & blueprint structures so malformed persisted JSON
        # (e.g. blueprint_json=true, reel_plan_json=[null], reel missing dialogue) NEVER crashes editor rendering!
        raw_rp = _jloads(row["reel_plan_json"], [])
        clean_rp: list[dict[str, Any]] = []
        if isinstance(raw_rp, list) and raw_rp:
            rp_ok = True
            for item in raw_rp:
                if (
                    not isinstance(item, dict)
                    or isinstance(item.get("reel"), bool)
                    or not isinstance(item.get("reel"), int)
                    or item["reel"] < 1
                    or isinstance(item.get("duration_sec"), bool)
                    or not isinstance(item.get("duration_sec"), int)
                    or not (4 <= item["duration_sec"] <= 30)
                    or item.get("mode") not in ("generate", "extend")
                ):
                    rp_ok = False
                    break
                clean_rp.append(
                    {"reel": item["reel"], "duration_sec": item["duration_sec"], "mode": item["mode"]}
                )
            if not rp_ok:
                clean_rp = []

        raw_st = _jloads(row["settings_json"], {})
        clean_st: dict[str, Any] = {}
        if isinstance(raw_st, dict):
            for k, v in raw_st.items():
                if not isinstance(k, str):
                    continue
                if k == "duration_sec":
                    if not isinstance(v, bool) and isinstance(v, int) and 4 <= v <= 90:
                        clean_st[k] = v
                elif k in ("title", "script", "aspect_ratio", "director_preset", "style_bible", "protagonist", "cinema_mode", "locale"):
                    if isinstance(v, str):
                        clean_st[k] = v
                elif k in ("character_asset_id", "scene_asset_id"):
                    if v is None or isinstance(v, str):
                        clean_st[k] = v
                elif isinstance(v, (str, bool)) or v is None:
                    clean_st[k] = v
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    try:
                        fv = float(v)
                        if math.isfinite(fv):
                            clean_st[k] = v
                    except OverflowError:
                        pass
        if "duration_sec" not in clean_st:
            clean_st["duration_sec"] = sum(r["duration_sec"] for r in clean_rp) if clean_rp else 0

        raw_bp = _jloads(row["blueprint_json"], {})
        clean_bp: dict[str, Any] = {"title": "", "synopsis": "", "reels": []}
        if isinstance(raw_bp, dict) and isinstance(raw_bp.get("reels"), list):
            bp_reels: list[dict[str, Any]] = []
            bp_ok = True
            for r in raw_bp["reels"]:
                if (
                    not isinstance(r, dict)
                    or isinstance(r.get("reel"), bool)
                    or not isinstance(r.get("reel"), int)
                    or r["reel"] < 1
                    or isinstance(r.get("duration_sec"), bool)
                    or not isinstance(r.get("duration_sec"), int)
                    or not (4 <= r["duration_sec"] <= 30)
                    or not isinstance(r.get("dialogue"), list)
                ):
                    bp_ok = False
                    break
                dlg_out: list[dict[str, Any]] = []
                for d in r["dialogue"]:
                    if not isinstance(d, dict):
                        bp_ok = False
                        break
                    raw_st_s = d.get("start_sec")
                    raw_ed_s = d.get("end_sec")
                    st_f = 0.0
                    ed_f = 0.0
                    for raw_ts, target_name in ((raw_st_s, "start"), (raw_ed_s, "end")):
                        if raw_ts is None:
                            continue
                        if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)):
                            bp_ok = False
                            break
                        try:
                            fv = float(raw_ts)
                        except OverflowError:
                            bp_ok = False
                            break
                        if not math.isfinite(fv):
                            bp_ok = False
                            break
                        if target_name == "start":
                            st_f = fv
                        else:
                            ed_f = fv
                    if not bp_ok:
                        break
                    dlg_out.append(
                        {
                            "speaker": d.get("speaker") if isinstance(d.get("speaker"), str) else "",
                            "text": d.get("text") if isinstance(d.get("text"), str) else "",
                            "start_sec": st_f,
                            "end_sec": ed_f,
                        }
                    )
                if not bp_ok:
                    break
                bp_reels.append(
                    {
                        "reel": r["reel"],
                        "duration_sec": r["duration_sec"],
                        "subject": r["subject"] if isinstance(r.get("subject"), str) else "",
                        "environment": r["environment"] if isinstance(r.get("environment"), str) else "",
                        "action": r["action"] if isinstance(r.get("action"), str) else "",
                        "camera": r["camera"] if isinstance(r.get("camera"), str) else "",
                        "lighting": r["lighting"] if isinstance(r.get("lighting"), str) else "",
                        "sound": r["sound"] if isinstance(r.get("sound"), str) else "",
                        "dialogue": dlg_out,
                    }
                )
            if bp_ok and bp_reels:
                clean_bp = {
                    "title": raw_bp["title"] if isinstance(raw_bp.get("title"), str) else "",
                    "synopsis": raw_bp["synopsis"] if isinstance(raw_bp.get("synopsis"), str) else "",
                    "reels": bp_reels,
                }
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "status": row["status"],
            "revision": int(row["revision"]),
            "writer_used": row["writer_used"],
            "is_fallback": bool(row["is_fallback"]),
            "writer_note": row["writer_note"],
            "effective_aspect_ratio": row["effective_aspect_ratio"],
            "reel_plan": clean_rp,
            "settings": clean_st,
            "blueprint": clean_bp,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_storyboard(
        self,
        *,
        project_id: str,
        writer_used: str,
        is_fallback: bool,
        writer_note: str | None,
        effective_aspect_ratio: str,
        reel_plan: list[dict[str, Any]],
        settings: dict[str, Any],
        blueprint: dict[str, Any],
        storyboard_id: str | None = None,
    ) -> dict[str, Any]:
        sid = storyboard_id or new_id("prv")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO storyboards(
                    id, project_id, status, revision, writer_used, is_fallback, writer_note,
                    effective_aspect_ratio, reel_plan_json, settings_json, blueprint_json,
                    created_at, updated_at
                ) VALUES (?, ?, 'draft', 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid, project_id, writer_used, 1 if is_fallback else 0, writer_note,
                    effective_aspect_ratio, _jdumps(reel_plan), _jdumps(settings), _jdumps(blueprint),
                    now, now,
                ),
            )
            row = conn.execute("SELECT * FROM storyboards WHERE id = ?", (sid,)).fetchone()
            assert row is not None
            return self._storyboard_from_row(row)

    def get_storyboard(self, storyboard_id: str, conn: sqlite3.Connection | None = None) -> dict[str, Any] | None:
        def _do(c: sqlite3.Connection) -> dict[str, Any] | None:
            row = c.execute("SELECT * FROM storyboards WHERE id = ?", (storyboard_id,)).fetchone()
            return self._storyboard_from_row(row) if row is not None else None

        if conn is not None:
            return _do(conn)
        with self.db.read() as c:
            return _do(c)

    def list_storyboards(self, project_id: str, status: str | None = None) -> list[dict[str, Any]]:
        clauses = ["project_id = ?"]
        params: list[Any] = [project_id]
        if status:
            clauses.append("status = ?")
            params.append(status)
        sql = f"SELECT * FROM storyboards WHERE {' AND '.join(clauses)} ORDER BY created_at DESC, id DESC"
        with self.db.read() as conn:
            return [self._storyboard_from_row(r) for r in conn.execute(sql, params).fetchall()]

    # ---------- Jobs ----------

    def _job_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        raw_sp = _jloads(d.pop("stage_params_json"), {})
        d["stage_params"] = raw_sp if isinstance(raw_sp, dict) else {}
        raw_steps = _jloads(d.pop("steps_json"), [])
        d["steps"] = raw_steps if isinstance(raw_steps, list) else []
        spec_val, spec_corrupt = _parse_dict_column(d.pop("spec_json"), allow_none=False)
        d["spec"] = spec_val if isinstance(spec_val, dict) else {}
        d["_spec_corrupt"] = spec_corrupt
        shots_val, shots_corrupt = _parse_shots_column(d.pop("shots_json"))
        d["shots"] = shots_val
        d["_shots_corrupt"] = shots_corrupt
        dub_val, _dub_corrupt = _parse_dict_column(d.pop("dub_plan_json"), allow_none=True)
        d["dub_plan"] = dub_val
        raw_cd = _jloads(d.pop("claimed_dispatches_json"), [])
        d["claimed_dispatches"] = raw_cd if isinstance(raw_cd, list) else []
        return d

    def insert_job(self, job: dict[str, Any], conn: sqlite3.Connection) -> dict[str, Any]:
        now = job.get("created_at") or utc_now_iso()
        upd = job.get("updated_at") or now
        conn.execute(
            """
            INSERT INTO jobs(
                id, project_id, title, operation, cinema_mode, storyboard_id,
                status, active_node, progress, stage_code, stage_params_json, stage_text,
                steps_json, spec_json, shots_json, dub_plan_json,
                dispatch_id, dispatch_claimed_at, claimed_dispatches_json, selected_resume_mode,
                state_revision, media_revision, output_asset_id, preview_asset_id,
                parent_job_id, parent_title, parent_revision,
                base_duration, extension_duration, target_duration, actual_duration,
                error_code, error_message, failed_stage, failed_reel, created_at, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?
            )
            """,
            (
                job["id"], job["project_id"], job["title"], job["operation"], job.get("cinema_mode"), job.get("storyboard_id"),
                job["status"], job.get("active_node"), int(job.get("progress", 0)),
                job.get("stage_code", "QUEUED"), _jdumps(job.get("stage_params") or {}), job.get("stage_text", ""),
                _jdumps(job.get("steps") or []), _jdumps(job.get("spec") or {}), _jdumps(job.get("shots") or []),
                _jdumps(job["dub_plan"]) if job.get("dub_plan") is not None else None,
                job["dispatch_id"], job.get("dispatch_claimed_at"), _jdumps(job.get("claimed_dispatches") or []),
                job.get("selected_resume_mode"),
                int(job.get("state_revision", 1)), int(job.get("media_revision", 0)),
                job.get("output_asset_id"), job.get("preview_asset_id"),
                job.get("parent_job_id"), job.get("parent_title"), job.get("parent_revision"),
                job.get("base_duration"), job.get("extension_duration"), job.get("target_duration"), job.get("actual_duration"),
                job.get("error_code"), job.get("error_message"), job.get("failed_stage"), job.get("failed_reel"),
                now, upd,
            ),
        )
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job["id"],)).fetchone()
        assert row is not None
        return self._attach_preview_provenance(conn, self._job_row_to_dict(row))

    def _attach_preview_provenance(self, conn: sqlite3.Connection, job_dict: dict[str, Any]) -> dict[str, Any]:
        """P1-R4-07, P0-R9-05, P0-R10-04, P1-R8-04, P1-R8-05, P1-R9-04 & P1-R10-01: Validate output provenance, dubbing source identity, and Cinema refs on disk."""
        raw_out_aid = job_dict.get("output_asset_id")
        out_aid = raw_out_aid.strip() if isinstance(raw_out_aid, str) and raw_out_aid.strip() else None
        if job_dict.get("operation") == "screen_dub":
            # P0-R9-05: Enforce identical source_asset_id, project ownership, source_video kind & disk availability!
            spec = job_dict.get("spec") if isinstance(job_dict.get("spec"), dict) else {}
            raw_src_aid = spec.get("source_asset_id")
            src_aid = raw_src_aid.strip() if isinstance(raw_src_aid, str) and raw_src_aid.strip() else None
            src_valid = False
            src_disk: Path | None = None
            src_sha: str | None = None
            if src_aid is not None:
                srow = conn.execute(
                    "SELECT id, project_id, kind, rel_path, sha256 FROM assets WHERE id = ?",
                    (src_aid,),
                ).fetchone()
                if srow is not None and srow["project_id"] == job_dict["project_id"] and srow["kind"] == "source_video":
                    src_sha = str(srow["sha256"] or "").strip() or None
                    if self.data_dir is not None:
                        try:
                            cand_disk = safe_resolve_under(self.data_dir, str(srow["rel_path"]))
                            if cand_disk.is_file():
                                src_valid = True
                                src_disk = cand_disk
                        except Exception:
                            src_valid = False
                    else:
                        src_valid = True
            job_dict["_source_video_valid"] = src_valid
            dub_plan = job_dict.get("dub_plan")
            if dub_plan is not None:
                plan_src = (
                    dub_plan.get("source_asset_id").strip()
                    if isinstance(dub_plan, dict) and isinstance(dub_plan.get("source_asset_id"), str)
                    else ""
                )
                matched = bool(src_valid and src_aid is not None and plan_src == src_aid)
                if matched and src_disk is not None:
                    src_probe = probe_av_streams_cached(src_disk)
                    if src_probe.get("probe_error"):
                        # P1-R16-02: Mark transient source probe error separately from confirmed mismatch!
                        job_dict["_dub_plan_probe_error"] = True
                        matched = False
                    else:
                        job_dict["_dub_plan_probe_error"] = False
                        matched = dub_plan_matches_source_probe(
                            dub_plan,
                            src_probe,
                            source_path=src_disk,
                            expected_asset_sha256=src_sha,
                            use_cache=True,
                        )
                job_dict["_dub_plan_source_matched"] = matched

            # P0-R10-04, P0-R11-04, P0-R12-04 & P0-R13-03: Share ONE filesystem- & stream-aware provenance validator across startup, job, & cover!
            if out_aid is not None:
                job_dict["_output_verified"] = is_screen_dub_output_verified(
                    conn,
                    project_id=job_dict["project_id"],
                    output_asset_id=out_aid,
                    media_revision=job_dict.get("media_revision"),
                    spec_source_asset_id=src_aid,
                    data_dir=self.data_dir,
                    use_cache=True,
                )

            if job_dict.get("preview_asset_id"):
                job_dict["_preview_verified"] = bool(
                    job_dict.get("_output_verified") is True
                    and is_screen_dub_thumbnail_verified(
                        conn,
                        project_id=job_dict["project_id"],
                        thumbnail_asset_id=job_dict["preview_asset_id"],
                        output_asset_id=out_aid,
                        media_revision=job_dict.get("media_revision"),
                        spec_source_asset_id=src_aid,
                        data_dir=self.data_dir,
                        use_cache=True,
                    )
                )
        else:
            if out_aid is not None:
                orow = conn.execute(
                    "SELECT id, project_id, kind, rel_path FROM assets WHERE id = ?",
                    (out_aid,),
                ).fetchone()
                out_ok = bool(orow is not None and orow["project_id"] == job_dict["project_id"] and orow["kind"] == "final_video")
                if out_ok and self.data_dir is not None:
                    try:
                        out_ok = safe_resolve_under(self.data_dir, str(orow["rel_path"])).is_file()
                    except Exception:
                        out_ok = False
                job_dict["_output_verified"] = out_ok
            spec = job_dict.get("spec") if isinstance(job_dict.get("spec"), dict) else {}
            settings = spec.get("settings") if isinstance(spec.get("settings"), dict) else {}
            cmode = str(job_dict.get("cinema_mode") or settings.get("cinema_mode") or "native_extend")
            missing_ref = bool(spec.get("missing_declared_ref"))
            unsupported_ref = False
            for key, expected_role in (("character_asset_id", "character"), ("scene_asset_id", "scene")):
                raw_aid = settings.get(key)
                if raw_aid is None or (isinstance(raw_aid, str) and not raw_aid.strip()):
                    continue
                if cmode == "storyboard_i2v":
                    unsupported_ref = True
                if not isinstance(raw_aid, str):
                    missing_ref = True
                    continue
                arow = conn.execute(
                    "SELECT id, project_id, role, rel_path FROM assets WHERE id = ?",
                    (raw_aid.strip(),),
                ).fetchone()
                if arow is None or arow["role"] != expected_role or (arow["project_id"] not in (None, job_dict["project_id"])):
                    missing_ref = True
                elif self.data_dir is not None:
                    # P1-R9-04: Validate backing reference file exists on disk during projection too!
                    try:
                        if not safe_resolve_under(self.data_dir, str(arow["rel_path"])).is_file():
                            missing_ref = True
                    except Exception:
                        missing_ref = True
            if missing_ref:
                job_dict["_missing_declared_ref"] = True
            if unsupported_ref:
                job_dict["_unsupported_cinema_ref"] = True
            sb_id = job_dict.get("storyboard_id")
            if isinstance(sb_id, str) and sb_id.strip():
                sb_row = conn.execute("SELECT reel_plan_json FROM storyboards WHERE id = ?", (sb_id.strip(),)).fetchone()
                if sb_row is not None:
                    sb_rp = _jloads(sb_row["reel_plan_json"], [])
                    if isinstance(sb_rp, list) and len(sb_rp) > 0 and all(isinstance(x, dict) for x in sb_rp):
                        job_dict["_storyboard_reel_plan"] = sb_rp
        return job_dict

    def get_job_raw(self, job_id: str, conn: sqlite3.Connection | None = None) -> dict[str, Any] | None:
        def _do(c: sqlite3.Connection) -> dict[str, Any] | None:
            row = c.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return self._attach_preview_provenance(c, self._job_row_to_dict(row))

        if conn is not None:
            return _do(conn)
        with self.db.read() as c:
            return _do(c)

    def list_jobs_raw(
        self,
        *,
        project_id: str | None = None,
        status: str | None = None,
        operation: str | None = None,
        parent_job_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if operation:
            clauses.append("operation = ?")
            params.append(operation)
        if parent_job_id:
            clauses.append("parent_job_id = ?")
            params.append(parent_job_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM jobs {where} ORDER BY created_at DESC, id DESC"
        with self.db.read() as conn:
            return [self._attach_preview_provenance(conn, self._job_row_to_dict(r)) for r in conn.execute(sql, params).fetchall()]

    def update_job_fields(
        self,
        job_id: str,
        patch: dict[str, Any],
        *,
        bump_state_revision: bool = True,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any] | None:
        json_cols = {
            "stage_params": "stage_params_json",
            "steps": "steps_json",
            "spec": "spec_json",
            "shots": "shots_json",
            "dub_plan": "dub_plan_json",
            "claimed_dispatches": "claimed_dispatches_json",
        }
        scalar_cols = {
            "title", "status", "active_node", "progress", "stage_code", "stage_text",
            "dispatch_id", "dispatch_claimed_at", "worker_owner", "selected_resume_mode",
            "media_revision", "output_asset_id", "preview_asset_id",
            "parent_job_id", "parent_title", "parent_revision",
            "base_duration", "extension_duration", "target_duration", "actual_duration",
            "error_code", "error_message", "failed_stage", "failed_reel", "storyboard_id",
        }

        def _do(c: sqlite3.Connection) -> dict[str, Any] | None:
            row = c.execute(
                "SELECT state_revision, project_id, operation, media_revision, output_asset_id, preview_asset_id, spec_json FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            # P0-R16-02 & P1-R16-05: When superseding an outgoing verified screen_dub output_asset_id,
            # durably backfill & record its publication provenance BEFORE replacing jobs.output_asset_id!
            if row["operation"] == "screen_dub":
                old_out = row["output_asset_id"]
                new_out = patch.get("output_asset_id") if "output_asset_id" in patch else old_out
                old_rev = int(row["media_revision"] or 0)
                if old_out and new_out and new_out != old_out and old_rev >= 1:
                    old_spec = _jloads(row["spec_json"], {})
                    old_src_id = (
                        str(old_spec.get("source_asset_id")).strip()
                        if isinstance(old_spec, dict) and isinstance(old_spec.get("source_asset_id"), str) and old_spec.get("source_asset_id").strip()
                        else None
                    )
                    if old_src_id and verify_screen_dub_output(
                        c,
                        project_id=row["project_id"],
                        output_asset_id=old_out,
                        media_revision=old_rev,
                        spec_source_asset_id=old_src_id,
                        data_dir=self.data_dir,
                        use_cache=False,
                    ) == "verified":
                        record_screen_dub_publication(
                            c,
                            asset_id=old_out,
                            job_id=job_id,
                            project_id=row["project_id"],
                            source_asset_id=old_src_id,
                            media_revision=old_rev,
                            thumbnail_asset_id=row["preview_asset_id"],
                        )
            sets: list[str] = []
            vals: list[Any] = []
            for k, v in patch.items():
                if k in json_cols:
                    sets.append(f"{json_cols[k]} = ?")
                    vals.append(None if v is None else _jdumps(v))
                elif k in scalar_cols:
                    sets.append(f"{k} = ?")
                    vals.append(v)
            if bump_state_revision:
                sets.append("state_revision = ?")
                vals.append(int(row["state_revision"]) + 1)
            sets.append("updated_at = ?")
            vals.append(utc_now_iso())
            vals.append(job_id)
            c.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", vals)
            updated = c.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._attach_preview_provenance(c, self._job_row_to_dict(updated)) if updated is not None else None

        if conn is not None:
            return _do(conn)
        with self.db.transaction() as c:
            return _do(c)

    # ---------- Idempotency ----------

    def get_idempotency(self, request_id: str, conn: sqlite3.Connection) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM idempotency_keys WHERE request_id = ?", (request_id,)).fetchone()
        if row is None:
            return None
        return {
            "request_id": row["request_id"],
            "method": row["method"],
            "canonical_path": row["canonical_path"],
            "payload_sha256": row["payload_sha256"],
            "job_ids": raw_jids if isinstance((raw_jids := _jloads(row["job_ids_json"], [])), list) else [],
            "response": raw_resp if isinstance((raw_resp := _jloads(row["response_json"], {})), dict) else {},
            "created_at": row["created_at"],
        }

    def save_idempotency(
        self,
        *,
        request_id: str,
        method: str,
        canonical_path: str,
        payload_sha256: str,
        job_ids: list[str],
        response: dict[str, Any],
        conn: sqlite3.Connection,
    ) -> None:
        conn.execute(
            """
            INSERT INTO idempotency_keys(
                request_id, method, canonical_path, payload_sha256, job_ids_json, response_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (request_id, method, canonical_path, payload_sha256, _jdumps(job_ids), _jdumps(response), utc_now_iso()),
        )

    # ---------- Publishing Accounts & Jobs ----------

    @staticmethod
    def _publish_account_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "platform": str(row["platform"]),
            "label": str(row["label"]),
            "platform_uid": str(row["platform_uid"]),
            "platform_nickname": row["platform_nickname"],
            "storage_rel_path": str(row["storage_rel_path"]),
            "status": str(row["status"]),
            "state_revision": int(row["state_revision"] or 1),
            "last_verified_at": row["last_verified_at"],
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    @staticmethod
    def _publish_job_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        raw_tags = _jloads(row["hashtags_json"], [])
        hashtags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
        return {
            "id": str(row["id"]),
            "platform": str(row["platform"]),
            "project_id": str(row["project_id"]),
            "source_job_id": str(row["source_job_id"]),
            "source_media_revision": int(row["source_media_revision"]),
            "source_asset_id": str(row["source_asset_id"]),
            "source_asset_sha256": str(row["source_asset_sha256"]),
            "account_id": str(row["account_id"]),
            "account_label": str(row["account_label"]),
            "expected_platform_uid": str(row["expected_platform_uid"]),
            "mode": str(row["mode"]),
            "schedule_at": row["schedule_at"],
            "framing": str(row["framing"]),
            "title": str(row["title"]),
            "description": str(row["description"] or ""),
            "hashtags": hashtags,
            "status": str(row["status"]),
            "progress": int(row["progress"] or 0),
            "stage_code": str(row["stage_code"] or "QUEUED"),
            "stage_text": str(row["stage_text"] or ""),
            "dispatch_id": str(row["dispatch_id"]),
            "worker_owner": row["worker_owner"],
            "worker_pid": int(row["worker_pid"]) if row["worker_pid"] is not None else None,
            "worker_pgid": int(row["worker_pgid"]) if row["worker_pgid"] is not None else None,
            "worker_started_at": float(row["worker_started_at"]) if row["worker_started_at"] is not None else None,
            "authorized_at": float(row["authorized_at"]) if row["authorized_at"] is not None else None,
            "quiescence_deadline": float(row["quiescence_deadline"]) if row["quiescence_deadline"] is not None else None,
            "worker_terminated_at": float(row["worker_terminated_at"]) if row["worker_terminated_at"] is not None else None,
            "packaged_rel_path": row["packaged_rel_path"],
            "screenshot_rel_path": row["screenshot_rel_path"],
            "remote_item_id": row["remote_item_id"],
            "error_code": row["error_code"],
            "error_message": row["error_message"],
            "reconciled_at": row["reconciled_at"],
            "reconcile_outcome": row["reconcile_outcome"],
            "reconcile_note": row["reconcile_note"],
            "state_revision": int(row["state_revision"] or 1),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def list_publish_accounts_raw(
        self,
        platform: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM publish_accounts"
        params: list[Any] = []
        if platform:
            sql += " WHERE platform = ?"
            params.append(platform)
        sql += " ORDER BY created_at DESC, id DESC"
        if conn is not None:
            return [self._publish_account_row_to_dict(r) for r in conn.execute(sql, params).fetchall()]
        with self.db.read() as c:
            return [self._publish_account_row_to_dict(r) for r in c.execute(sql, params).fetchall()]

    def get_publish_account_raw(
        self,
        account_id: str,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any] | None:
        if conn is not None:
            row = conn.execute("SELECT * FROM publish_accounts WHERE id = ?", (account_id,)).fetchone()
            return self._publish_account_row_to_dict(row) if row is not None else None
        with self.db.read() as c:
            row = c.execute("SELECT * FROM publish_accounts WHERE id = ?", (account_id,)).fetchone()
            return self._publish_account_row_to_dict(row) if row is not None else None

    def get_publish_account_by_uid(
        self,
        platform: str,
        platform_uid: str,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM publish_accounts WHERE platform = ? AND platform_uid = ?"
        if conn is not None:
            row = conn.execute(sql, (platform, platform_uid)).fetchone()
            return self._publish_account_row_to_dict(row) if row is not None else None
        with self.db.read() as c:
            row = c.execute(sql, (platform, platform_uid)).fetchone()
            return self._publish_account_row_to_dict(row) if row is not None else None

    def upsert_publish_account(
        self,
        *,
        platform: str,
        label: str,
        platform_uid: str,
        platform_nickname: str | None,
        storage_rel_path: str,
        status: str = "ready",
        account_id: str | None = None,
        last_verified_at: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        verified_ts = last_verified_at if last_verified_at is not None else now

        def _do(c: sqlite3.Connection) -> dict[str, Any]:
            existing = c.execute(
                "SELECT * FROM publish_accounts WHERE platform = ? AND platform_uid = ?",
                (platform, platform_uid),
            ).fetchone()
            if existing is not None:
                eff_label = label.strip() or str(existing["label"])
                eff_nick = platform_nickname if platform_nickname is not None else existing["platform_nickname"]
                c.execute(
                    """
                    UPDATE publish_accounts
                    SET label = ?, platform_nickname = ?, storage_rel_path = ?,
                        status = ?, state_revision = state_revision + 1,
                        last_verified_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (eff_label, eff_nick, storage_rel_path, status, verified_ts, now, existing["id"]),
                )
                row = c.execute("SELECT * FROM publish_accounts WHERE id = ?", (existing["id"],)).fetchone()
                assert row is not None
                return self._publish_account_row_to_dict(row)

            aid = account_id or new_id("acc")
            eff_label = label.strip() or (platform_nickname or "Douyin Account")
            c.execute(
                """
                INSERT INTO publish_accounts(
                    id, platform, label, platform_uid, platform_nickname,
                    storage_rel_path, status, state_revision, last_verified_at,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (aid, platform, eff_label, platform_uid, platform_nickname, storage_rel_path, status, verified_ts, now, now),
            )
            row = c.execute("SELECT * FROM publish_accounts WHERE id = ?", (aid,)).fetchone()
            assert row is not None
            return self._publish_account_row_to_dict(row)

        if conn is not None:
            return _do(conn)
        with self.db.transaction() as c:
            return _do(c)

    def update_publish_account_status(
        self,
        account_id: str,
        *,
        status: str,
        platform_nickname: str | None = None,
        last_verified_at: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()

        def _do(c: sqlite3.Connection) -> dict[str, Any] | None:
            row = c.execute("SELECT * FROM publish_accounts WHERE id = ?", (account_id,)).fetchone()
            if row is None:
                return None
            eff_nick = platform_nickname if platform_nickname is not None else row["platform_nickname"]
            eff_ver = last_verified_at if last_verified_at is not None else row["last_verified_at"]
            c.execute(
                """
                UPDATE publish_accounts
                SET status = ?, platform_nickname = ?, last_verified_at = ?,
                    state_revision = state_revision + 1, updated_at = ?
                WHERE id = ?
                """,
                (status, eff_nick, eff_ver, now, account_id),
            )
            updated = c.execute("SELECT * FROM publish_accounts WHERE id = ?", (account_id,)).fetchone()
            return self._publish_account_row_to_dict(updated) if updated is not None else None

        if conn is not None:
            return _do(conn)
        with self.db.transaction() as c:
            return _do(c)

    def update_existing_publish_account(
        self,
        account_id: str,
        *,
        expected_platform_uid: str,
        label: str,
        platform_nickname: str | None,
        storage_rel_path: str,
        status: str = "ready",
        last_verified_at: str | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any] | None:
        """Strictly update an existing bound account; returns None if deleted (NEVER resurrects via INSERT!)."""
        now = utc_now_iso()
        verified_ts = last_verified_at if last_verified_at is not None else now

        def _do(c: sqlite3.Connection) -> dict[str, Any] | None:
            row = c.execute(
                "SELECT * FROM publish_accounts WHERE id = ? AND platform_uid = ?",
                (account_id, expected_platform_uid),
            ).fetchone()
            if row is None:
                return None
            eff_label = label.strip() or str(row["label"])
            eff_nick = platform_nickname if platform_nickname is not None else row["platform_nickname"]
            cur = c.execute(
                """
                UPDATE publish_accounts
                SET label = ?, platform_nickname = ?, storage_rel_path = ?,
                    status = ?, state_revision = state_revision + 1,
                    last_verified_at = ?, updated_at = ?
                WHERE id = ? AND platform_uid = ?
                """,
                (eff_label, eff_nick, storage_rel_path, status, verified_ts, now, account_id, expected_platform_uid),
            )
            if cur.rowcount != 1:
                return None
            updated = c.execute("SELECT * FROM publish_accounts WHERE id = ?", (account_id,)).fetchone()
            return self._publish_account_row_to_dict(updated) if updated is not None else None

        if conn is not None:
            return _do(conn)
        with self.db.transaction() as c:
            return _do(c)

    def delete_publish_account(self, account_id: str, conn: sqlite3.Connection) -> bool:
        cur = conn.execute("DELETE FROM publish_accounts WHERE id = ?", (account_id,))
        return cur.rowcount > 0

    def insert_publish_job(self, data: dict[str, Any], conn: sqlite3.Connection) -> dict[str, Any]:
        now = data.get("created_at") or utc_now_iso()
        updated_at = data.get("updated_at") or now
        pid = data["id"]
        conn.execute(
            """
            INSERT INTO publish_jobs(
                id, platform, project_id, source_job_id, source_media_revision,
                source_asset_id, source_asset_sha256, account_id, account_label,
                expected_platform_uid, mode, schedule_at, framing, title, description,
                hashtags_json, status, progress, stage_code, stage_text, dispatch_id,
                worker_owner, worker_pid, worker_pgid, worker_started_at, authorized_at,
                quiescence_deadline, worker_terminated_at, packaged_rel_path,
                screenshot_rel_path, remote_item_id, error_code, error_message,
                reconciled_at, reconcile_outcome, reconcile_note, state_revision,
                created_at, updated_at
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?
            )
            """,
            (
                pid,
                data.get("platform", "douyin"),
                data["project_id"],
                data["source_job_id"],
                int(data["source_media_revision"]),
                data["source_asset_id"],
                data["source_asset_sha256"],
                data["account_id"],
                data["account_label"],
                data["expected_platform_uid"],
                data["mode"],
                data.get("schedule_at"),
                data["framing"],
                data["title"],
                data.get("description", ""),
                _jdumps(data.get("hashtags") or []),
                data.get("status", "queued"),
                int(data.get("progress", 0)),
                data.get("stage_code", "QUEUED"),
                data.get("stage_text", ""),
                data["dispatch_id"],
                data.get("worker_owner"),
                data.get("worker_pid"),
                data.get("worker_pgid"),
                data.get("worker_started_at"),
                data.get("authorized_at"),
                data.get("quiescence_deadline"),
                data.get("worker_terminated_at"),
                data.get("packaged_rel_path"),
                data.get("screenshot_rel_path"),
                data.get("remote_item_id"),
                data.get("error_code"),
                data.get("error_message"),
                data.get("reconciled_at"),
                data.get("reconcile_outcome"),
                data.get("reconcile_note"),
                int(data.get("state_revision", 1)),
                now,
                updated_at,
            ),
        )
        row = conn.execute("SELECT * FROM publish_jobs WHERE id = ?", (pid,)).fetchone()
        assert row is not None
        return self._publish_job_row_to_dict(row)

    def get_publish_job_raw(
        self,
        publish_id: str,
        conn: sqlite3.Connection | None = None,
    ) -> dict[str, Any] | None:
        if conn is not None:
            row = conn.execute("SELECT * FROM publish_jobs WHERE id = ?", (publish_id,)).fetchone()
            return self._publish_job_row_to_dict(row) if row is not None else None
        with self.db.read() as c:
            row = c.execute("SELECT * FROM publish_jobs WHERE id = ?", (publish_id,)).fetchone()
            return self._publish_job_row_to_dict(row) if row is not None else None

    def list_publish_jobs_raw(
        self,
        *,
        project_id: str | None = None,
        source_job_id: str | None = None,
        limit: int = 50,
        conn: sqlite3.Connection | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        if source_job_id:
            clauses.append("source_job_id = ?")
            params.append(source_job_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        lim = max(1, min(200, int(limit or 50)))
        sql = f"SELECT * FROM publish_jobs{where} ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(lim)
        if conn is not None:
            return [self._publish_job_row_to_dict(r) for r in conn.execute(sql, params).fetchall()]
        with self.db.read() as c:
            return [self._publish_job_row_to_dict(r) for r in c.execute(sql, params).fetchall()]

    def list_publish_jobs_for_snapshot(
        self,
        *,
        terminal_limit: int = 100,
        conn: sqlite3.Connection | None = None,
    ) -> list[dict[str, Any]]:
        """Include ALL unresolved/active publish jobs plus the latest N terminal publish jobs."""
        sql_unresolved = (
            "SELECT * FROM publish_jobs "
            "WHERE status IN ('queued','preparing','uploading','submitting','needs_reconciliation') "
            "ORDER BY created_at DESC, id DESC"
        )
        sql_terminal = (
            "SELECT * FROM publish_jobs "
            "WHERE status IN ('done','failed','cancelled') "
            "ORDER BY created_at DESC, id DESC LIMIT ?"
        )

        def _do(c: sqlite3.Connection) -> list[dict[str, Any]]:
            u_rows = [self._publish_job_row_to_dict(r) for r in c.execute(sql_unresolved).fetchall()]
            t_rows = [self._publish_job_row_to_dict(r) for r in c.execute(sql_terminal, (max(1, int(terminal_limit)),)).fetchall()]
            combined = {r["id"]: r for r in u_rows}
            for r in t_rows:
                combined.setdefault(r["id"], r)
            return sorted(combined.values(), key=lambda x: (x["created_at"], x["id"]), reverse=True)

        if conn is not None:
            return _do(conn)
        with self.db.read() as c:
            return _do(c)

    def has_unresolved_publish_job(
        self,
        account_id: str,
        source_job_id: str,
        source_media_revision: int,
        conn: sqlite3.Connection,
    ) -> bool:
        row = conn.execute(
            """
            SELECT 1 FROM publish_jobs
            WHERE account_id = ? AND source_job_id = ? AND source_media_revision = ?
              AND status IN ('queued','preparing','uploading','submitting','needs_reconciliation')
            LIMIT 1
            """,
            (account_id, source_job_id, int(source_media_revision)),
        ).fetchone()
        return row is not None

    def unresolved_publish_ids_for_job(self, job_id: str, conn: sqlite3.Connection) -> list[str]:
        rows = conn.execute(
            """
            SELECT id FROM publish_jobs
            WHERE source_job_id = ?
              AND status IN ('queued','preparing','uploading','submitting','needs_reconciliation')
            ORDER BY created_at DESC, id DESC
            """,
            (job_id,),
        ).fetchall()
        return [str(r["id"]) for r in rows]

    def unresolved_publish_ids_for_project(self, project_id: str, conn: sqlite3.Connection) -> list[str]:
        rows = conn.execute(
            """
            SELECT id FROM publish_jobs
            WHERE project_id = ?
              AND status IN ('queued','preparing','uploading','submitting','needs_reconciliation')
            ORDER BY created_at DESC, id DESC
            """,
            (project_id,),
        ).fetchall()
        return [str(r["id"]) for r in rows]

    def unresolved_publish_ids_for_account(self, account_id: str, conn: sqlite3.Connection) -> list[str]:
        rows = conn.execute(
            """
            SELECT id FROM publish_jobs
            WHERE account_id = ?
              AND status IN ('queued','preparing','uploading','submitting','needs_reconciliation')
            ORDER BY created_at DESC, id DESC
            """,
            (account_id,),
        ).fetchall()
        return [str(r["id"]) for r in rows]
