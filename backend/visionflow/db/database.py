from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal

from visionflow.media.ffmpeg import (
    probe_av_streams,
    probe_av_streams_cached,
    video_stream_hashes,
    video_stream_hashes_cached,
)
from visionflow.media.thumbnails import extract_video_thumbnail, file_sha256, file_sha256_cached, safe_resolve_under

SCHEMA_FILE = Path(__file__).with_name("schema.sql")
CURRENT_SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:14]}"


def _norm_asset_rel(rp: str | None) -> str:
    return str(rp or "").replace("\\", "/").strip().lstrip("./").lower()


def _extract_spec_source_asset_id(spec_json_or_dict: str | dict | None) -> str | None:
    parsed = spec_json_or_dict
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed or "{}")
        except Exception:
            return None
    if isinstance(parsed, dict) and isinstance(parsed.get("source_asset_id"), str):
        val = parsed["source_asset_id"].strip()
        return val or None
    return None


def _is_sha256_hex(val: object) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    return len(s) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in s)


def _snapshot_file_with_sha256(src_path: Path, dst_path: Path) -> str:
    """P0-R16-03: Copy a file into a private immutable snapshot while computing SHA-256 in a single pass."""
    h = hashlib.sha256()
    with open(src_path, "rb") as rf, open(dst_path, "wb") as wf:
        while True:
            chunk = rf.read(256 * 1024)
            if not chunk:
                break
            h.update(chunk)
            wf.write(chunk)
    return h.hexdigest()


def record_screen_dub_publication(
    conn: sqlite3.Connection,
    *,
    asset_id: str,
    job_id: str,
    project_id: str,
    source_asset_id: str,
    media_revision: int,
    thumbnail_asset_id: str | None = None,
    created_at: str | None = None,
) -> bool:
    """P0-R16-02 & P1-R16-05: Persist durable per-revision publication provenance for a verified screen_dub release.
    Refuses to record conflicting asset source bindings.
    """
    aid = str(asset_id or "").strip()
    jid = str(job_id or "").strip()
    pid = str(project_id or "").strip()
    sid = str(source_asset_id or "").strip()
    rev = int(media_revision or 0)
    tid = str(thumbnail_asset_id).strip() if isinstance(thumbnail_asset_id, str) and thumbnail_asset_id.strip() else None
    if not aid or not jid or not pid or not sid or rev < 1 or aid == sid:
        return False
    out_a = conn.execute(
        "SELECT id, project_id, kind, derived_from_asset_id FROM assets WHERE id = ? LIMIT 1",
        (aid,),
    ).fetchone()
    if out_a is None or out_a["project_id"] != pid or out_a["kind"] != "final_video":
        return False
    existing_der = (
        str(out_a["derived_from_asset_id"]).strip()
        if isinstance(out_a["derived_from_asset_id"], str) and str(out_a["derived_from_asset_id"]).strip()
        else None
    )
    if existing_der is not None and existing_der != sid:
        return False
    if existing_der is None:
        conn.execute(
            "UPDATE assets SET derived_from_asset_id = ? WHERE id = ? AND derived_from_asset_id IS NULL",
            (sid, aid),
        )
    conn.execute(
        """
        INSERT OR IGNORE INTO screen_dub_publications(
            asset_id, job_id, project_id, source_asset_id, media_revision, thumbnail_asset_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (aid, jid, pid, sid, rev, tid, created_at or utc_now_iso()),
    )
    return True


def verify_screen_dub_output(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    output_asset_id: str | None,
    media_revision: int | None,
    spec_source_asset_id: str | None = None,
    data_dir: Path | None = None,
    use_cache: bool = False,
    override_output_path: Path | None = None,
    override_output_sha256: str | None = None,
) -> Literal["verified", "mismatch", "inconclusive"]:
    """P0-R10-04..P0-R16-04 & P1-R14-03..P1-R16-03:
    Tri-state filesystem- & stream-aware provenance validator for screen_dub outputs.
    Operates on immutable snapshots during uncached delivery verification, isolates unrelated recording I/O errors,
    and treats transient probe/stream-hash failures on intact primary OR secondary recordings as 'inconclusive'.
    """
    out_id = output_asset_id.strip() if isinstance(output_asset_id, str) and output_asset_id.strip() else None
    src_id = spec_source_asset_id.strip() if isinstance(spec_source_asset_id, str) and spec_source_asset_id.strip() else None
    if int(media_revision or 0) < 1 or out_id is None or out_id == src_id:
        return "mismatch"
    out_a = conn.execute(
        "SELECT id, project_id, kind, rel_path, sha256, derived_from_asset_id FROM assets WHERE id = ? LIMIT 1",
        (out_id,),
    ).fetchone()
    if out_a is None or out_a["project_id"] != project_id or out_a["kind"] != "final_video":
        return "mismatch"

    # P0-R15-02: Bind every screen_dub release to an authoritative source_video ID (from job spec or asset derived_from_asset_id)!
    asset_src_id = (
        str(out_a["derived_from_asset_id"]).strip()
        if isinstance(out_a["derived_from_asset_id"], str) and str(out_a["derived_from_asset_id"]).strip()
        else None
    )
    if src_id is not None and asset_src_id is not None and src_id != asset_src_id:
        return "mismatch"
    bound_src_id = src_id or asset_src_id

    out_rel_n = _norm_asset_rel(out_a["rel_path"])
    out_sha_n = str(out_a["sha256"] or "").strip().lower()
    src_rows = conn.execute(
        "SELECT id, rel_path, sha256 FROM assets WHERE project_id = ? AND kind = 'source_video'",
        (project_id,),
    ).fetchall()
    for sr in src_rows:
        if sr["id"] == out_a["id"]:
            return "mismatch"
        if out_rel_n and _norm_asset_rel(sr["rel_path"]) == out_rel_n:
            return "mismatch"
        sr_sha = str(sr["sha256"] or "").strip().lower()
        if out_sha_n and sr_sha and out_sha_n == sr_sha:
            return "mismatch"

    if data_dir is not None:
        try:
            if not _is_sha256_hex(out_sha_n):
                return "mismatch"
            out_storage_disk = safe_resolve_under(data_dir, str(out_a["rel_path"]))
            out_storage_res = out_storage_disk.resolve() if out_storage_disk.exists() else None
            sha_fn = file_sha256_cached if use_cache else file_sha256
            probe_fn = probe_av_streams_cached if use_cache else probe_av_streams
            vhash_fn = video_stream_hashes_cached if use_cache else video_stream_hashes

            with tempfile.TemporaryDirectory(prefix="vf_vfy_") as vdir_str:
                vdir = Path(vdir_str)
                if override_output_path is not None:
                    out_vfy_path = override_output_path.resolve()
                    if not out_vfy_path.is_file():
                        return "mismatch"
                    out_live_sha = (
                        override_output_sha256.strip().lower()
                        if isinstance(override_output_sha256, str) and _is_sha256_hex(override_output_sha256)
                        else sha_fn(out_vfy_path)
                    )
                else:
                    if not out_storage_disk.is_file():
                        return "mismatch"
                    if use_cache:
                        out_vfy_path = out_storage_disk.resolve()
                        out_live_sha = sha_fn(out_vfy_path)
                    else:
                        out_vfy_path = vdir / f"out{out_storage_disk.suffix or '.mp4'}"
                        out_live_sha = _snapshot_file_with_sha256(out_storage_disk.resolve(), out_vfy_path)

                if out_live_sha != out_sha_n:
                    return "mismatch"

                out_probe = probe_fn(out_vfy_path)
                if out_probe.get("probe_error"):
                    return "inconclusive"
                if not out_probe["valid_video"] or int(out_probe.get("video_stream_count", 0)) != 1:
                    return "mismatch"

                # P0-R15-02: Require authoritative release-specific source binding (never let an unrelated recording B satisfy unbound A!)
                if bound_src_id is None:
                    return "mismatch"
                primary_src = next((sr for sr in src_rows if sr["id"] == bound_src_id), None)
                if primary_src is None:
                    return "mismatch"

                saw_inconclusive = False

                # Step 1 (P0-R14-04, P0-R15-02, P0-R16-03 & P1-R15-01): Strictly authenticate the release's OWN original source recording!
                p_sha = str(primary_src["sha256"] or "").strip().lower()
                if not _is_sha256_hex(p_sha) or p_sha == out_live_sha:
                    return "mismatch"
                try:
                    p_disk = safe_resolve_under(data_dir, str(primary_src["rel_path"]))
                except Exception:
                    return "mismatch"
                if not p_disk.is_file():
                    return "mismatch"
                p_disk_res = p_disk.resolve()
                if out_storage_res is not None:
                    if p_disk_res == out_storage_res:
                        return "mismatch"
                    try:
                        if os.path.samefile(out_storage_res, p_disk_res):
                            return "mismatch"
                    except OSError:
                        pass
                if use_cache:
                    p_vfy_path = p_disk_res
                    p_live_sha = sha_fn(p_vfy_path)
                else:
                    p_vfy_path = vdir / f"primary{p_disk.suffix or '.mp4'}"
                    p_live_sha = _snapshot_file_with_sha256(p_disk_res, p_vfy_path)
                if p_live_sha != p_sha:
                    return "mismatch"
                p_probe = probe_fn(p_vfy_path)
                if p_probe.get("probe_error"):
                    return "inconclusive"
                if not p_probe["valid_video"]:
                    return "mismatch"
                out_elem, out_md5 = vhash_fn(out_vfy_path, out_probe.get("video_stream_index"))
                p_elem, p_md5 = vhash_fn(p_vfy_path, p_probe.get("video_stream_index"))
                if (out_elem and p_elem and p_elem == out_elem) or (out_md5 and p_md5 and p_md5 == out_md5):
                    return "mismatch"
                if not out_elem or not out_md5 or not p_elem or not p_md5:
                    saw_inconclusive = True

                # Step 2 (P0-R16-04, P1-R15-02 & P1-R16-03): Project-wide duplicate detection against OTHER intact recordings!
                # Isolate missing/unreadable/corrupt unrelated recordings without invalidating release A,
                # while failing closed ('inconclusive') when an intact secondary recording's probe or stream hash fails transiently!
                for sr_idx, sr in enumerate(src_rows):
                    if sr["id"] == bound_src_id:
                        continue
                    sr_sha = str(sr["sha256"] or "").strip().lower()
                    if sr_sha and sr_sha == out_live_sha:
                        return "mismatch"
                    try:
                        sr_disk = safe_resolve_under(data_dir, str(sr["rel_path"]))
                    except Exception:
                        continue
                    if not sr_disk.is_file():
                        continue
                    sr_disk_res = sr_disk.resolve()
                    if out_storage_res is not None:
                        if sr_disk_res == out_storage_res:
                            return "mismatch"
                        try:
                            if os.path.samefile(out_storage_res, sr_disk_res):
                                return "mismatch"
                        except OSError:
                            pass
                    try:
                        if use_cache:
                            sr_vfy_path = sr_disk_res
                            sr_live_sha = sha_fn(sr_vfy_path)
                        else:
                            # Compute live digest directly or via snapshot; catch per-recording OSError cleanly!
                            sr_live_sha = sha_fn(sr_disk_res)
                            if _is_sha256_hex(sr_sha) and sr_live_sha != sr_sha:
                                continue
                            sr_vfy_path = vdir / f"sec_{sr_idx}{sr_disk.suffix or '.mp4'}"
                            sr_live_sha = _snapshot_file_with_sha256(sr_disk_res, sr_vfy_path)
                    except OSError:
                        # P1-R16-03: Unreadable unrelated recording B must NEVER escape to outer "mismatch" handler!
                        continue
                    if sr_live_sha == out_live_sha:
                        return "mismatch"
                    if _is_sha256_hex(sr_sha) and sr_live_sha != sr_sha:
                        continue
                    sr_probe = probe_fn(sr_vfy_path)
                    if sr_probe.get("probe_error"):
                        # P0-R16-04: Intact unrelated recording B had transient probe error -> fail closed as inconclusive!
                        saw_inconclusive = True
                        continue
                    if not sr_probe["valid_video"]:
                        continue
                    sr_elem, sr_md5 = vhash_fn(sr_vfy_path, sr_probe.get("video_stream_index"))
                    if (out_elem and sr_elem and sr_elem == out_elem) or (out_md5 and sr_md5 and sr_md5 == out_md5):
                        return "mismatch"
                    if not sr_elem or not sr_md5:
                        # P0-R16-04: Intact unrelated recording B had incomplete stream hashes -> fail closed as inconclusive!
                        saw_inconclusive = True

                if saw_inconclusive:
                    return "inconclusive"
        except Exception:
            return "mismatch"
    return "verified"


def is_screen_dub_output_verified(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    output_asset_id: str | None,
    media_revision: int | None,
    spec_source_asset_id: str | None = None,
    data_dir: Path | None = None,
    use_cache: bool = False,
) -> bool:
    """Fail-closed boolean wrapper around verify_screen_dub_output() for all read/delivery gates."""
    return (
        verify_screen_dub_output(
            conn,
            project_id=project_id,
            output_asset_id=output_asset_id,
            media_revision=media_revision,
            spec_source_asset_id=spec_source_asset_id,
            data_dir=data_dir,
            use_cache=use_cache,
        )
        == "verified"
    )


def verify_screen_dub_thumbnail(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    thumbnail_asset_id: str | None,
    output_asset_id: str | None,
    media_revision: int | None,
    spec_source_asset_id: str | None = None,
    data_dir: Path | None = None,
    use_cache: bool = False,
    override_thumb_path: Path | None = None,
    override_thumb_sha256: str | None = None,
) -> Literal["verified", "mismatch", "inconclusive"]:
    """P0-R12-04, P0-R13-04, P0-R16-03 & P1-R14-03: Tri-state validator for screen_dub thumbnails."""
    thumb_id = thumbnail_asset_id.strip() if isinstance(thumbnail_asset_id, str) and thumbnail_asset_id.strip() else None
    out_id = output_asset_id.strip() if isinstance(output_asset_id, str) and output_asset_id.strip() else None
    if thumb_id is None or out_id is None:
        return "mismatch"
    out_state = verify_screen_dub_output(
        conn,
        project_id=project_id,
        output_asset_id=out_id,
        media_revision=media_revision,
        spec_source_asset_id=spec_source_asset_id,
        data_dir=data_dir,
        use_cache=use_cache,
    )
    if out_state == "mismatch":
        return "mismatch"
    prev_a = conn.execute(
        "SELECT id, project_id, kind, rel_path, sha256, derived_from_asset_id FROM assets WHERE id = ? LIMIT 1",
        (thumb_id,),
    ).fetchone()
    if (
        prev_a is None
        or prev_a["project_id"] != project_id
        or prev_a["kind"] != "thumbnail"
        or prev_a["derived_from_asset_id"] != out_id
    ):
        return "mismatch"
    if data_dir is not None:
        try:
            stored_sha = str(prev_a["sha256"] or "").strip().lower()
            if not _is_sha256_hex(stored_sha):
                return "mismatch"
            if override_thumb_path is not None:
                if not override_thumb_path.is_file():
                    return "mismatch"
                live_tsha = (
                    override_thumb_sha256.strip().lower()
                    if isinstance(override_thumb_sha256, str) and _is_sha256_hex(override_thumb_sha256)
                    else file_sha256(override_thumb_path.resolve())
                )
                if live_tsha != stored_sha:
                    return "mismatch"
            else:
                prev_disk = safe_resolve_under(data_dir, str(prev_a["rel_path"]))
                if not prev_disk.is_file():
                    return "mismatch"
                sha_fn = file_sha256_cached if use_cache else file_sha256
                if sha_fn(prev_disk.resolve()) != stored_sha:
                    return "mismatch"
        except Exception:
            return "mismatch"
    return out_state


def is_screen_dub_thumbnail_verified(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    thumbnail_asset_id: str | None,
    output_asset_id: str | None,
    media_revision: int | None,
    spec_source_asset_id: str | None = None,
    data_dir: Path | None = None,
    use_cache: bool = False,
) -> bool:
    """Fail-closed boolean wrapper around verify_screen_dub_thumbnail()."""
    return (
        verify_screen_dub_thumbnail(
            conn,
            project_id=project_id,
            thumbnail_asset_id=thumbnail_asset_id,
            output_asset_id=output_asset_id,
            media_revision=media_revision,
            spec_source_asset_id=spec_source_asset_id,
            data_dir=data_dir,
            use_cache=use_cache,
        )
        == "verified"
    )


def verify_screen_dub_project_cover(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    cover_asset_id: str | None,
    data_dir: Path | None = None,
    use_cache: bool = False,
) -> Literal["verified", "mismatch", "inconclusive"]:
    """P0-R12-04, P0-R13-04 & P1-R14-03: Tri-state cover provenance validator."""
    cov_id = cover_asset_id.strip() if isinstance(cover_asset_id, str) and cover_asset_id.strip() else None
    if cov_id is None:
        return "mismatch"
    candidates = conn.execute(
        """
        SELECT output_asset_id, preview_asset_id, media_revision, spec_json
        FROM jobs
        WHERE project_id = ?
          AND operation = 'screen_dub'
          AND status = 'done'
          AND media_revision >= 1
          AND preview_asset_id = ?
          AND output_asset_id IS NOT NULL
        """,
        (project_id, cov_id),
    ).fetchall()
    saw_inconclusive = False
    for cand in candidates:
        st = verify_screen_dub_thumbnail(
            conn,
            project_id=project_id,
            thumbnail_asset_id=cand["preview_asset_id"],
            output_asset_id=cand["output_asset_id"],
            media_revision=cand["media_revision"],
            spec_source_asset_id=_extract_spec_source_asset_id(cand["spec_json"]),
            data_dir=data_dir,
            use_cache=use_cache,
        )
        if st == "verified":
            return "verified"
        if st == "inconclusive":
            saw_inconclusive = True
    return "inconclusive" if saw_inconclusive else "mismatch"


def is_screen_dub_project_cover_verified(
    conn: sqlite3.Connection,
    *,
    project_id: str,
    cover_asset_id: str | None,
    data_dir: Path | None = None,
    use_cache: bool = False,
) -> bool:
    """Fail-closed boolean wrapper around verify_screen_dub_project_cover()."""
    return (
        verify_screen_dub_project_cover(
            conn,
            project_id=project_id,
            cover_asset_id=cover_asset_id,
            data_dir=data_dir,
            use_cache=use_cache,
        )
        == "verified"
    )


def is_asset_media_accessible(
    conn: sqlite3.Connection,
    asset_row: sqlite3.Row | dict,
    *,
    data_dir: Path | None = None,
    use_cache: bool = True,
    override_asset_path: Path | None = None,
    override_asset_sha256: str | None = None,
) -> bool:
    """P0-R14-05, P0-R16-02 & P0-R16-03: Enforce screen_dub derivative quarantine at media delivery, asset listing,
    and SSE snapshots. Rejects conflicting current bindings conclusively (never falling through to historical lookup)
    and requires durable screen_dub_publications provenance for superseded historical revision playback.
    """
    pid = asset_row["project_id"]
    if pid is None:
        return True
    kind = str(asset_row["kind"] or "")
    if kind not in ("final_video", "thumbnail"):
        return True
    prow = conn.execute("SELECT type FROM projects WHERE id = ? LIMIT 1", (pid,)).fetchone()
    if prow is None or prow["type"] != "screen_dub":
        return True
    aid = str(asset_row["id"])
    if kind == "final_video":
        # Check authoritative current-job bindings first; if ANY job currently references output_asset_id = aid,
        # its verdict is conclusive and MUST NEVER fall through to historical publication lookup (P0-R16-02)!
        cands = conn.execute(
            """
            SELECT id, output_asset_id, media_revision, spec_json
            FROM jobs
            WHERE project_id = ?
              AND operation = 'screen_dub'
              AND output_asset_id = ?
            """,
            (pid, aid),
        ).fetchall()
        if cands:
            for c in cands:
                if (
                    verify_screen_dub_output(
                        conn,
                        project_id=pid,
                        output_asset_id=c["output_asset_id"],
                        media_revision=c["media_revision"],
                        spec_source_asset_id=_extract_spec_source_asset_id(c["spec_json"]),
                        data_dir=data_dir,
                        use_cache=use_cache,
                        override_output_path=override_asset_path,
                        override_output_sha256=override_asset_sha256,
                    )
                    == "verified"
                ):
                    return True
            return False

        # Historical / superseded release playback: require durable publication provenance linking
        # exact (asset_id, job_id, project_id, source_asset_id, media_revision) — NEVER fabricate media_revision=1!
        pub = conn.execute(
            """
            SELECT job_id, source_asset_id, media_revision
            FROM screen_dub_publications
            WHERE asset_id = ? AND project_id = ?
            LIMIT 1
            """,
            (aid, pid),
        ).fetchone()
        if pub is None:
            return False
        jrow = conn.execute(
            "SELECT id, spec_json FROM jobs WHERE id = ? AND project_id = ? AND operation = 'screen_dub' LIMIT 1",
            (pub["job_id"], pid),
        ).fetchone()
        if jrow is None or _extract_spec_source_asset_id(jrow["spec_json"]) != pub["source_asset_id"]:
            return False
        return (
            verify_screen_dub_output(
                conn,
                project_id=pid,
                output_asset_id=aid,
                media_revision=pub["media_revision"],
                spec_source_asset_id=pub["source_asset_id"],
                data_dir=data_dir,
                use_cache=use_cache,
                override_output_path=override_asset_path,
                override_output_sha256=override_asset_sha256,
            )
            == "verified"
        )

    cands = conn.execute(
        """
        SELECT output_asset_id, preview_asset_id, media_revision, spec_json
        FROM jobs
        WHERE project_id = ?
          AND operation = 'screen_dub'
          AND preview_asset_id = ?
        """,
        (pid, aid),
    ).fetchall()
    if cands:
        for c in cands:
            if (
                verify_screen_dub_thumbnail(
                    conn,
                    project_id=pid,
                    thumbnail_asset_id=c["preview_asset_id"],
                    output_asset_id=c["output_asset_id"],
                    media_revision=c["media_revision"],
                    spec_source_asset_id=_extract_spec_source_asset_id(c["spec_json"]),
                    data_dir=data_dir,
                    use_cache=use_cache,
                    override_thumb_path=override_asset_path,
                    override_thumb_sha256=override_asset_sha256,
                )
                == "verified"
            ):
                return True
        return False

    pub_t = conn.execute(
        """
        SELECT asset_id, job_id, source_asset_id, media_revision
        FROM screen_dub_publications
        WHERE thumbnail_asset_id = ? AND project_id = ?
        LIMIT 1
        """,
        (aid, pid),
    ).fetchone()
    if pub_t is None:
        return False
    jrow_t = conn.execute(
        "SELECT id, spec_json FROM jobs WHERE id = ? AND project_id = ? AND operation = 'screen_dub' LIMIT 1",
        (pub_t["job_id"], pid),
    ).fetchone()
    if jrow_t is None or _extract_spec_source_asset_id(jrow_t["spec_json"]) != pub_t["source_asset_id"]:
        return False
    return (
        verify_screen_dub_thumbnail(
            conn,
            project_id=pid,
            thumbnail_asset_id=aid,
            output_asset_id=pub_t["asset_id"],
            media_revision=pub_t["media_revision"],
            spec_source_asset_id=pub_t["source_asset_id"],
            data_dir=data_dir,
            use_cache=use_cache,
            override_thumb_path=override_asset_path,
            override_thumb_sha256=override_asset_sha256,
        )
        == "verified"
    )


class Database:
    """SQLite WAL connection factory with serialized write transactions."""

    def __init__(self, db_path: Path, *, data_dir: Path | None = None) -> None:
        self.db_path = Path(db_path).resolve()
        self.data_dir = Path(data_dir).resolve() if data_dir is not None else self.db_path.parent
        self._write_lock = threading.RLock()

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def initialize(self) -> None:
        sql = SCHEMA_FILE.read_text(encoding="utf-8")
        with self._write_lock:
            conn = self.connect()
            try:
                conn.executescript(sql)
                # Ensure additive columns exist when upgrading an existing v1 database
                sess_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
                if "expires_at" not in sess_cols:
                    conn.execute("ALTER TABLE sessions ADD COLUMN expires_at TEXT")
                if "token_fingerprint" not in sess_cols:
                    conn.execute("ALTER TABLE sessions ADD COLUMN token_fingerprint TEXT")
                job_cols = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
                if "worker_owner" not in job_cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN worker_owner TEXT")
                asset_cols = {r["name"] for r in conn.execute("PRAGMA table_info(assets)").fetchall()}
                if "derived_from_asset_id" not in asset_cols:
                    conn.execute("ALTER TABLE assets ADD COLUMN derived_from_asset_id TEXT")
                # P0-R10-04, P0-R11-04, P0-R12-04, P0-R14-04 & P1-R14-03: Quarantine confirmed invalid screen_dub outputs while preserving durable releases on transient inconclusive verification!
                dub_jobs_with_out = conn.execute(
                    "SELECT id, project_id, status, media_revision, output_asset_id, preview_asset_id, spec_json FROM jobs WHERE operation = 'screen_dub' AND (output_asset_id IS NOT NULL OR status = 'done')"
                ).fetchall()
                for djo in dub_jobs_with_out:
                    spec_src_aid = _extract_spec_source_asset_id(djo["spec_json"])
                    out_id = djo["output_asset_id"]
                    out_state = verify_screen_dub_output(
                        conn,
                        project_id=djo["project_id"],
                        output_asset_id=out_id,
                        media_revision=djo["media_revision"],
                        spec_source_asset_id=spec_src_aid,
                        data_dir=self.data_dir,
                    )
                    if out_state == "verified" and out_id is not None and spec_src_aid is not None:
                        # P0-R16-02 & P1-R15-04: Backfill immutable source binding AND durable publication provenance!
                        record_screen_dub_publication(
                            conn,
                            asset_id=out_id,
                            job_id=djo["id"],
                            project_id=djo["project_id"],
                            source_asset_id=spec_src_aid,
                            media_revision=int(djo["media_revision"] or 1),
                            thumbnail_asset_id=djo["preview_asset_id"],
                        )
                    elif out_state == "mismatch":
                        if djo["status"] == "done":
                            conn.execute(
                                """
                                UPDATE jobs
                                SET status = 'failed', active_node = NULL, stage_code = 'FAILED',
                                    error_code = 'PUBLISH_FAILED', output_asset_id = NULL,
                                    preview_asset_id = NULL, media_revision = 0, updated_at = ?
                                WHERE id = ?
                                """,
                                (utc_now_iso(), djo["id"]),
                            )
                        elif out_id is not None:
                            conn.execute(
                                "UPDATE jobs SET output_asset_id = NULL, preview_asset_id = NULL, updated_at = ? WHERE id = ?",
                                (utc_now_iso(), djo["id"]),
                            )
                # P1-R4-07, P0-R12-04, P0-R13-04 & P1-R14-03: Verify historical screen_dub thumbnails; preserve on inconclusive, regenerate/detach only on confirmed mismatch!
                dub_jobs_with_prev = conn.execute(
                    "SELECT id, project_id, title, status, media_revision, output_asset_id, preview_asset_id, spec_json FROM jobs WHERE operation = 'screen_dub' AND preview_asset_id IS NOT NULL"
                ).fetchall()
                for dj in dub_jobs_with_prev:
                    spec_src_id = _extract_spec_source_asset_id(dj["spec_json"])
                    prev_state = (
                        verify_screen_dub_thumbnail(
                            conn,
                            project_id=dj["project_id"],
                            thumbnail_asset_id=dj["preview_asset_id"],
                            output_asset_id=dj["output_asset_id"],
                            media_revision=dj["media_revision"],
                            spec_source_asset_id=spec_src_id,
                            data_dir=self.data_dir,
                            use_cache=False,
                        )
                        if dj["status"] == "done"
                        else "mismatch"
                    )
                    if prev_state == "mismatch":
                        regen_tid: str | None = None
                        if dj["status"] == "done" and dj["output_asset_id"] and verify_screen_dub_output(
                            conn,
                            project_id=dj["project_id"],
                            output_asset_id=dj["output_asset_id"],
                            media_revision=dj["media_revision"],
                            spec_source_asset_id=spec_src_id,
                            data_dir=self.data_dir,
                            use_cache=False,
                        ) == "verified":
                            old_prev_row = conn.execute(
                                "SELECT derived_from_asset_id FROM assets WHERE id = ? LIMIT 1",
                                (dj["preview_asset_id"],),
                            ).fetchone()
                            out_row = conn.execute(
                                "SELECT rel_path FROM assets WHERE id = ? LIMIT 1",
                                (dj["output_asset_id"],),
                            ).fetchone()
                            if (
                                old_prev_row is not None
                                and old_prev_row["derived_from_asset_id"] == dj["output_asset_id"]
                                and out_row is not None
                            ):
                                try:
                                    out_disk = safe_resolve_under(self.data_dir, str(out_row["rel_path"]))
                                    new_tid = new_id("ast")
                                    new_trel = f"projects/{dj['project_id']}/thumbs/{new_tid}.jpg"
                                    new_tdisk = safe_resolve_under(self.data_dir, new_trel)
                                    if extract_video_thumbnail(out_disk, new_tdisk):
                                        now_iso = utc_now_iso()
                                        conn.execute(
                                            """
                                            INSERT INTO assets(
                                                id, project_id, kind, role, name, mime_type, rel_path, sha256,
                                                size_bytes, width, height, duration_sec, derived_from_asset_id, created_at
                                            ) VALUES (?, ?, 'thumbnail', 'media', ?, 'image/jpeg', ?, ?, ?, NULL, NULL, NULL, ?, ?)
                                            """,
                                            (
                                                new_tid,
                                                dj["project_id"],
                                                f"{dj['title']}_v{int(dj['media_revision'] or 1)}.jpg"[:120],
                                                new_trel,
                                                file_sha256(new_tdisk),
                                                new_tdisk.stat().st_size,
                                                dj["output_asset_id"],
                                                now_iso,
                                            ),
                                        )
                                        regen_tid = new_tid
                                except Exception:
                                    regen_tid = None
                        conn.execute(
                            "UPDATE jobs SET preview_asset_id = ?, updated_at = ? WHERE id = ?",
                            (regen_tid, utc_now_iso(), dj["id"]),
                        )
                # P1-07, P1-R3-07, P0-R12-04 & P1-R14-03: Enforce sanitized-output provenance for screen_dub covers; preserve durable cover on inconclusive!
                dub_projects = conn.execute(
                    "SELECT id, cover_asset_id FROM projects WHERE type = 'screen_dub' AND cover_asset_id IS NOT NULL"
                ).fetchall()
                for dp in dub_projects:
                    cov_state = verify_screen_dub_project_cover(
                        conn,
                        project_id=dp["id"],
                        cover_asset_id=dp["cover_asset_id"],
                        data_dir=self.data_dir,
                    )
                    if cov_state in ("verified", "inconclusive"):
                        continue
                    safe_cover: str | None = None
                    done_cands = conn.execute(
                        """
                        SELECT output_asset_id, preview_asset_id, media_revision, spec_json
                        FROM jobs
                        WHERE project_id = ?
                          AND operation = 'screen_dub'
                          AND status = 'done'
                          AND media_revision >= 1
                          AND output_asset_id IS NOT NULL
                          AND preview_asset_id IS NOT NULL
                        ORDER BY updated_at DESC, id DESC
                        """,
                        (dp["id"],),
                    ).fetchall()
                    for cand in done_cands:
                        if is_screen_dub_thumbnail_verified(
                            conn,
                            project_id=dp["id"],
                            thumbnail_asset_id=cand["preview_asset_id"],
                            output_asset_id=cand["output_asset_id"],
                            media_revision=cand["media_revision"],
                            spec_source_asset_id=_extract_spec_source_asset_id(cand["spec_json"]),
                            data_dir=self.data_dir,
                        ):
                            safe_cover = cand["preview_asset_id"]
                            break
                    if dp["cover_asset_id"] != safe_cover:
                        conn.execute(
                            "UPDATE projects SET cover_asset_id = ?, updated_at = ? WHERE id = ?",
                            (safe_cover, utc_now_iso(), dp["id"]),
                        )
                # P1-R3-08: Backfill durable upload_receipts for any pre-upgrade completed upload_sessions!
                completed_sessions = conn.execute(
                    """
                    SELECT us.*
                    FROM upload_sessions us
                    LEFT JOIN upload_receipts ur ON ur.upload_id = us.upload_id
                    WHERE us.completed_job_id IS NOT NULL AND ur.upload_id IS NULL
                    """
                ).fetchall()
                for cs in completed_sessions:
                    idem_row = conn.execute(
                        "SELECT response_json FROM idempotency_keys WHERE request_id = ?",
                        (cs["request_id"],),
                    ).fetchone()
                    resp_json = (
                        idem_row["response_json"]
                        if idem_row is not None
                        else json.dumps({"ok": True, "job_ids": [cs["completed_job_id"]]}, ensure_ascii=False)
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO upload_receipts(
                            upload_id, project_id, request_id, filename, total_chunks, total_size,
                            meta_json, chunk_hashes_json, response_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cs["upload_id"], cs["project_id"], cs["request_id"], cs["filename"],
                            cs["total_chunks"], cs["total_size"], cs["meta_json"],
                            cs["chunk_hashes_json"], resp_json, cs["updated_at"] or utc_now_iso(),
                        ),
                    )
                row = conn.execute(
                    "SELECT version FROM schema_version WHERE version = ?",
                    (CURRENT_SCHEMA_VERSION,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO schema_version(version, applied_at) VALUES (?, ?)",
                        (CURRENT_SCHEMA_VERSION, utc_now_iso()),
                    )
            finally:
                conn.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self.connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
