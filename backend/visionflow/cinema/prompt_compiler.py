from __future__ import annotations

import hashlib
import json
from typing import Any

from visionflow.cinema.spec import has_no_dialogue_directive, strip_inline_spoken_dialogue


def compile_reel_prompt(
    reel: dict[str, Any],
    settings: dict[str, Any],
    *,
    is_extend: bool = False,
    ref_image_role: str | None = None,
    ref_image_roles: list[str] | None = None,
    from_approved_bp: bool = False,
) -> str:
    """Compile a 6-layer BlueprintReel into an authoritative video prompt with exact 06.2f dialogue timing."""
    forbid_speech = has_no_dialogue_directive(str(settings.get("script") or ""))

    def _clean(val: Any) -> str:
        text = str(val or "").strip()
        if forbid_speech or from_approved_bp:
            return strip_inline_spoken_dialogue(text)
        return text

    sections: list[str] = []
    if _clean(reel.get("subject")):
        sections.append(f"[SUBJECT] {_clean(reel.get('subject'))}")
    if _clean(reel.get("environment")):
        sections.append(f"[ENVIRONMENT] {_clean(reel.get('environment'))}")
    if _clean(reel.get("action")):
        sections.append(f"[ACTION] {_clean(reel.get('action'))}")
    if _clean(reel.get("camera")):
        sections.append(f"[CAMERA] {_clean(reel.get('camera'))}")
    if _clean(reel.get("lighting")):
        sections.append(f"[LIGHTING] {_clean(reel.get('lighting'))}")
    if _clean(reel.get("sound")):
        sections.append(f"[SOUND] {_clean(reel.get('sound'))}")

    style_bible = _clean(settings.get("style_bible"))
    if style_bible:
        sections.append(f"[STYLE] {style_bible}")

    cues = [
        dl
        for dl in (reel.get("dialogue") or [])
        if isinstance(dl, dict) and str(dl.get("text") or "").strip()
    ]
    if forbid_speech:
        sections.append(
            "[PERFORMANCE] Strictly no spoken dialogue or lip-synced speech; natural facial emotion and physical foley only."
        )
    elif cues:
        perf_lines = ["[PERFORMANCE] Authoritative On-Camera Lip-Synced Dialogue:"]
        for dl in cues:
            raw_st = dl.get("start_sec")
            raw_ed = dl.get("end_sec")
            st = round(float(0.0 if raw_st is None else raw_st), 2)
            ed = round(float((st + 1.5) if raw_ed is None else raw_ed), 2)
            speaker = str(dl.get("speaker") or "").strip()
            spk_tag = f"{speaker}: " if speaker else ""
            perf_lines.append(
                f'- [{st:06.2f}s-{ed:06.2f}s] (clear natural lip-sync): "{spk_tag}{str(dl["text"]).strip()}"'
            )
        sections.append("\n".join(perf_lines))
    elif from_approved_bp:
        sections.append(
            "[PERFORMANCE] Strictly no spoken dialogue or lip-synced speech; natural facial emotion and physical foley only."
        )

    body = "\n".join(sections).strip()

    roles: list[str] = list(ref_image_roles) if ref_image_roles is not None else ([ref_image_role] if ref_image_role else [])
    if len(roles) >= 2:
        slot_clauses = [
            f"@Image{i} solely as an actor identity and wardrobe reference"
            if r == "character"
            else f"@Image{i} solely as an architectural/lighting atmosphere reference"
            for i, r in enumerate(roles, 1)
        ]
        joined_clauses = " and ".join(slot_clauses)
        if is_extend:
            prefix = (
                "Continue seamlessly from the end of @Video1 without repeating prior action "
                f"(@Video1 determines starting pose, ongoing motion trajectory, lighting, and acoustic continuity; "
                f"use {joined_clauses}—do not reproduce any reference photo as frame zero):\n"
            )
        else:
            prefix = (
                f"Use {joined_clauses} "
                "(follow the planned physical action and camera choreography from the opening instant; "
                "do not reproduce any reference photo as frame zero):\n"
            )
        return prefix + body

    single_role = roles[0] if len(roles) == 1 else None
    if is_extend and single_role is not None:
        if single_role == "character":
            prefix = (
                "Continue seamlessly from the end of @Video1 without repeating prior action "
                "(@Video1 determines starting pose, ongoing motion trajectory, lighting, and acoustic continuity; "
                "use @Image1 solely as an actor identity and wardrobe reference—do not reproduce the reference photo as frame zero):\n"
            )
        else:
            prefix = (
                "Continue seamlessly from the end of @Video1 "
                "(@Video1 determines motion and acoustic continuity; "
                "use @Image1 solely as an architectural/lighting atmosphere reference—do not reproduce the reference photo as frame zero):\n"
            )
        return prefix + body

    if is_extend:
        return (
            "Continue seamlessly from the end of @Video1 without repeating prior action, "
            "preserving exact character appearance, motion momentum, lighting, and acoustic room tone:\n"
            + body
        )

    if single_role is not None:
        if single_role == "character":
            prefix = (
                "Use @Image1 solely as an identity and wardrobe reference for the protagonist "
                "(preserve facial identity, hair, and clothing throughout the film; follow the planned physical action "
                "and camera choreography from the opening instant; do not reproduce the reference photo as frame zero):\n"
            )
        else:
            prefix = (
                "Use @Image1 solely as a scene geography and lighting mood reference "
                "(follow the planned camera movement and action freely; do not reproduce the reference photo as frame zero):\n"
            )
        return prefix + body

    return body


def compute_reel_fingerprint(
    compiled_prompt: str,
    duration_sec: int,
    aspect_ratio: str,
    is_extend: bool,
    *,
    ref_image_sha256: str = "",
    ref_image_sha256s: list[str] | None = None,
    prev_clip_sha256: str = "",
) -> str:
    if ref_image_sha256s is not None:
        norm_shas = [str(s or "") for s in ref_image_sha256s if str(s or "").strip()]
        ref_digest = norm_shas[0] if len(norm_shas) == 1 else ",".join(norm_shas)
    else:
        ref_digest = str(ref_image_sha256 or "")
    payload = {
        "prompt": compiled_prompt,
        "duration_sec": int(duration_sec),
        "aspect_ratio": str(aspect_ratio),
        "is_extend": bool(is_extend),
        "ref_image_sha256": ref_digest,
        "prev_clip_sha256": str(prev_clip_sha256 or ""),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
