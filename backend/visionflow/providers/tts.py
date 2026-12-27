from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

from visionflow.config import SecretsStore


class TTSProviderError(RuntimeError):
    pass


class EdgeTTSProvider:
    """Synthesizes speech tracks using edge-tts (Python package or CLI fallback)."""

    def __init__(self, secrets: SecretsStore) -> None:
        self._secrets = secrets

    def synthesize(self, text: str, voice: str, out_path: Path, *, rate: str = "+0%", timeout: int = 90) -> Path:
        clean_text = str(text or "").strip()
        if not clean_text:
            raise TTSProviderError("Narration text is empty.")

        tts_cfg = self._secrets.get_effective()["tts"]
        proxy = tts_cfg.get("proxy")
        tts_bin = str(tts_cfg.get("bin") or "edge-tts").strip()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Prefer in-process edge_tts library when available to avoid shell escaping quirks.
        try:
            import edge_tts  # type: ignore

            async def _run() -> None:
                kwargs = {"text": clean_text, "voice": voice, "rate": rate}
                if proxy:
                    kwargs["proxy"] = proxy
                comm = edge_tts.Communicate(**kwargs)
                await comm.save(str(out_path))

            asyncio.run(_run())
            if out_path.is_file() and out_path.stat().st_size > 0:
                return out_path
        except Exception as lib_exc:
            # Fall back to configured CLI binary if installed.
            if not shutil.which(tts_bin):
                raise TTSProviderError(f"Edge-TTS synthesis failed: {lib_exc}") from lib_exc

        cmd = [tts_bin, "--voice", voice, "--rate", rate, "--text", clean_text, "--write-media", str(out_path)]
        if proxy:
            cmd.extend(["--proxy", str(proxy)])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        except Exception as exc:
            raise TTSProviderError(f"Edge-TTS subprocess failed: {exc}") from exc
        if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            raise TTSProviderError(f"Edge-TTS CLI failed with exit code {proc.returncode}.")
        return out_path
