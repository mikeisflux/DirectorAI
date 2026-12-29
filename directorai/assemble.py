"""Stage 3: conform every clip to one format, concatenate, write an EDL."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from . import voice
from .config import Config
from .plan import load_shots
from .render import clip_path, final_clip


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-6:])
        raise RuntimeError(f"{cmd[0]} failed:\n{tail}")


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    picture = [s.get("duration") for s in data.get("streams", []) if s["codec_type"] == "video"]
    try:
        video = float(picture[0])
    except (IndexError, TypeError, ValueError):  # some containers only give the file's length
        video = float(data["format"]["duration"])
    return {
        "duration": float(data["format"]["duration"]),
        "video": video,
        "has_audio": any(s["codec_type"] == "audio" for s in data.get("streams", [])),
    }


def normalize_clip(src: Path, dest: Path, cfg: Config, line: Path | None = None, sound: Path | None = None) -> None:
    """Re-encode to the movie's size/fps with a stereo 48 kHz track (silent if the clip has none).

    With `line` (a character's spoken line) that audio replaces the clip's own, and the last frame
    is held if the line runs longer than the picture. `sound` is where to take the audio from when
    `src` has none (an upscaled clip whose graph dropped the original's sound)."""
    w, h = cfg.width, cfg.height
    vf = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={cfg.fps},format=yuv420p")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    info = probe(src)
    length = info["video"]
    if line is not None:
        hold = (voice.seconds(line) or 0.0) + 0.3 - length
        if hold > 0.01:
            vf += f",tpad=stop_mode=clone:stop_duration={hold:.3f}"
            length += hold
        cmd += ["-i", str(line), "-map", "0:v:0", "-map", "1:a:0", "-af", "aresample=48000,apad"]
    elif info["has_audio"]:
        cmd += ["-map", "0:v:0", "-map", "0:a:0", "-af", "aresample=48000,apad"]
    elif sound is not None and probe(sound)["has_audio"]:
        cmd += ["-i", str(sound), "-map", "0:v:0", "-map", "1:a:0", "-af", "aresample=48000,apad"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v:0", "-map", "1:a:0"]
    tmp = dest.with_name(dest.stem + ".part.mp4")
    # an explicit length, not -shortest: with padded audio, recent FFmpeg builds overshoot the picture
    cmd += ["-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-t", f"{length:.3f}", str(tmp)]
    _run(cmd)
    tmp.replace(dest)


def _timecode(frames: int, fps: int) -> str:
    return f"{frames // (3600 * fps):02d}:{frames // (60 * fps) % 60:02d}:{frames // fps % 60:02d}:{frames % fps:02d}"


def write_edl(entries: list[tuple[str, float]], fps: int, dest: Path, title: str) -> None:
    """CMX3600 EDL: one cut per clip. Reel/clip names match files in work/05_normalized."""
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    rec = 0
    for i, (name, seconds) in enumerate(entries, start=1):
        n = max(1, round(seconds * fps))
        lines.append(f"{i:03d}  AX       AA/V  C        "
                     f"{_timecode(0, fps)} {_timecode(n, fps)} {_timecode(rec, fps)} {_timecode(rec + n, fps)}")
        lines.append(f"* FROM CLIP NAME: {name}")
        rec += n
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_assemble(cfg: Config, name: str = "rough_cut") -> Path:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} not found on PATH. Install FFmpeg first.")
    shots = load_shots(cfg.shot_list_path)
    clips = [(s, final_clip(cfg, s)) for s in shots]
    missing = [s["shot_id"] for s, p in clips if not p.exists()]
    clips = [(s, p) for s, p in clips if p.exists()]
    if not clips:
        raise RuntimeError("No rendered clips found. Run `directorai render` first.")
    if missing:
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        print(f"[assemble] WARNING: {len(missing)} shot(s) have no clip and are left out: {shown}")

    cfg.normalized_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{cfg.width}x{cfg.height}@{cfg.fps}"
    stamp_file = cfg.normalized_dir / "format.txt"
    if not stamp_file.exists() or stamp_file.read_text() != stamp:
        for old in cfg.normalized_dir.glob("*.mp4"):
            old.unlink()
        stamp_file.write_text(stamp)

    # which spoken line went into each conformed clip, so a changed or removed line is noticed
    lines_file = cfg.normalized_dir / "lines.json"
    try:
        lines_used = json.loads(lines_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        lines_used = {}

    entries: list[tuple[str, float]] = []
    concat = cfg.work_dir / "concat.txt"
    with open(concat, "w", encoding="utf-8") as f:
        for i, (s, src) in enumerate(clips, start=1):
            dest = cfg.normalized_dir / f"{s['shot_id']}.mp4"
            # a clip that already talks (LTX speaking in the character's voice) keeps its own sound
            line = None if probe(clip_path(cfg, s))["has_audio"] else voice.voice_path(cfg, s)
            stamp = f"{line.name}:{line.stat().st_mtime_ns}" if line else ""
            if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime or lines_used.get(s["shot_id"], "") != stamp:
                print(f"[conform {i}/{len(clips)}] {src.name}" + (f" + {voice.speaker_of(cfg, s)}'s line" if line else ""))
                normalize_clip(src, dest, cfg, line, clip_path(cfg, s) if src != clip_path(cfg, s) else None)
                lines_used[s["shot_id"]] = stamp
                lines_file.write_text(json.dumps(lines_used), encoding="utf-8")
            entries.append((dest.name, probe(dest)["duration"]))
            escaped = dest.resolve().as_posix().replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    movie = cfg.output_dir / f"{name}.mp4"
    _run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
          "-c", "copy", "-movflags", "+faststart", str(movie)])
    write_edl(entries, cfg.fps, cfg.output_dir / f"{name}.edl", name)
    total = sum(d for _, d in entries)
    print(f"[assemble] {len(entries)} clips, {int(total // 60)}m{total % 60:04.1f}s -> {movie}")
    print(f"[assemble] EDL for DaVinci Resolve -> {cfg.output_dir / (name + '.edl')}")
    return movie
