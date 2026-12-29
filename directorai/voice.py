"""Character voices: every spoken line is read by a TTS graph in that character's own voice clip."""

from __future__ import annotations

import copy
import json
import re
import subprocess
from pathlib import Path

from . import comfy
from .config import Config

VOICE_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def speaker_of(cfg: Config, shot: dict) -> str | None:
    """Name of the voice that speaks this shot's line, or None if that character has no voice clip.

    The shot's "speaker" wins; without one, a shot showing exactly one character is spoken by them.
    """
    names = {name.lower(): name for name in cfg.voices}
    speaker = str(shot.get("speaker") or "").strip()
    if not speaker:
        chars = [str(c).strip() for c in shot.get("characters") or []]
        speaker = chars[0] if len(chars) == 1 else ""
    return names.get(speaker.lower())


def wanted(cfg: Config, shot: dict) -> dict | None:
    """What this shot's voice file has to be made from; None when it has no line to voice."""
    line = str(shot.get("dialogue_line") or "").strip()
    name = speaker_of(cfg, shot)
    if not line or not name:
        return None
    sample = Path(cfg.voices[name])
    return {"line": line, "speaker": name, "sample": sample.as_posix(),
            "sample_mtime": sample.stat().st_mtime if sample.is_file() else None}


def _meta_path(cfg: Config, shot: dict) -> Path:
    return cfg.voice_dir / f"{shot['shot_id']}.json"


def voice_path(cfg: Config, shot: dict) -> Path | None:
    """The finished voice file for this shot, if it still matches the line, speaker and voice clip."""
    want = wanted(cfg, shot)
    if want is None:
        return None
    try:
        meta = json.loads(_meta_path(cfg, shot).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    path = cfg.voice_dir / str(meta.get("file", ""))
    if {k: meta.get(k) for k in want} != want or not path.is_file():
        return None
    return path


def forget(cfg: Config, shot_id: str) -> None:
    for old in cfg.voice_dir.glob(f"{shot_id}.*"):
        old.unlink()


def seconds(path: Path) -> float | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, check=True).stdout
        return float(out.strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def upload_sample(cfg: Config, client: comfy.ComfyClient, name: str, uploaded: dict[str, str]) -> str:
    """Put a character's voice clip on the ComfyUI side (once per run) and return its name there."""
    sample = Path(cfg.voices[name])
    if not sample.is_file():
        raise comfy.ComfyError(f"the voice clip for {name} is missing: {sample}")
    if name not in uploaded:
        slug = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        uploaded[name] = client.upload_file(sample, f"directorai_voice_{slug}{sample.suffix.lower()}")
    return uploaded[name]


def make_voice(cfg: Config, client: comfy.ComfyClient, template: dict, shot: dict, uploaded: dict[str, str]) -> Path:
    """Run the TTS graph for one shot. `uploaded` caches each voice clip's name on the ComfyUI side."""
    want = wanted(cfg, shot)
    wf = copy.deepcopy(template)
    comfy.set_text(wf, "TTS_TEXT", want["line"])
    comfy.set_audio(wf, "VOICE_SAMPLE", upload_sample(cfg, client, want["speaker"], uploaded))
    # seeds stay as saved in the graph: the same seed keeps a character's delivery steadier from line to line
    outputs = client.run(wf)
    file = comfy.pick_audio(outputs, comfy.find_node(wf, "OUTPUT_AUDIO"))
    cfg.voice_dir.mkdir(parents=True, exist_ok=True)
    forget(cfg, shot["shot_id"])
    dest = cfg.voice_dir / f"{shot['shot_id']}{Path(file['filename']).suffix.lower()}"
    client.download(file, dest)
    _meta_path(cfg, shot).write_text(json.dumps({**want, "file": dest.name}), encoding="utf-8")
    return dest
