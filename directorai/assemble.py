"""Stage 3: conform every clip to one format, lay in voices and on-screen text, concatenate, write an EDL and subtitles."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from . import voice
from .config import Config
from .plan import load_shots
from .render import clip_path, final_clip, frame_rate


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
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


def _ass_time(t: float) -> str:
    cs = max(0, round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def write_ass(segments: list[dict], cfg: Config, dest: Path) -> None:
    """On-screen text for one shot: captions in a box along the bottom, thoughts in italics above them."""
    size = max(18, cfg.height // 19)
    margin = cfg.width // 12
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {cfg.width}
PlayResY: {cfg.height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: narration,Arial,{size},&H00FFFFFF,&H00FFFFFF,&HA0000000,&HA0000000,0,0,0,0,100,100,0,0,3,{size // 3},0,2,{margin},{margin},{cfg.height // 16},1
Style: thought,Arial,{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,1,0,0,100,100,0,0,1,{max(2, size // 12)},1,2,{margin},{margin},{cfg.height // 16},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for seg in segments:
        text = " ".join(seg["text"].split()).replace("{", "(").replace("}", ")").replace("\\", "/")
        events.append(f"Dialogue: 0,{_ass_time(seg['start'])},{_ass_time(seg['end'])},{seg['kind']},,0,0,0,,{text}")
    dest.write_text(head + "\n".join(events) + "\n", encoding="utf-8")


def retime_filter(cfg: Config, rate: float | None) -> tuple[str, str]:
    """(ffmpeg filter, what it does in words) that brings a clip at `rate` frames a second to the movie's.

    A slower clip gets motion-interpolated in-between frames when the project asks for that; otherwise
    frames are repeated (or dropped, for a faster clip). A clip already at the movie's rate is untouched."""
    if rate and rate < cfg.fps - 0.5 and cfg.smooth_low_fps:
        return (f"minterpolate=fps={cfg.fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,",
                f"{rate:g} to {cfg.fps} frames a second with in-between frames (ffmpeg)")
    if rate and abs(rate - cfg.fps) > 0.5:
        return "", f"{rate:g} to {cfg.fps} frames a second by {'repeating' if rate < cfg.fps else 'dropping'} frames"
    return "", ""


def normalize_clip(src: Path, dest: Path, cfg: Config, line: Path | None = None, sound: Path | None = None,
                   heard: dict | None = None, retime: str = "") -> None:
    """Re-encode to the movie's size/fps with a stereo 48 kHz track (silent if there is nothing to hear).

    With `line` (a character's spoken line) that audio replaces the clip's own, and the last frame
    is held if the line runs longer than the picture. `sound` is where to take the audio from when
    `src` has none (an upscaled clip whose graph dropped the original's sound). `heard` is the
    shot's voice.plan_audio(): its captions and thoughts are laid in first, holding the first frame
    of a clip that talks by itself, and those marked "show" are drawn on the picture."""
    w, h = cfg.width, cfg.height
    # `retime` (in-between frames) runs first, on the clip's own small picture: far quicker than after scaling up
    vf = (f"{retime}scale={w}:{h}:force_original_aspect_ratio=decrease,"
          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={cfg.fps},format=yuv420p")
    src, dest = src.resolve(), dest.resolve()
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    info = probe(src)
    segments = heard["segments"] if heard else []
    lead = heard["lead"] if heard else 0.0
    if heard:
        length = heard["length"]
    else:
        length = max(info["video"], (voice.seconds(line) or 0.0) + 0.3) if line is not None else info["video"]
    hold = length - lead - info["video"]
    pad = ([f"start_mode=clone:start_duration={lead:.3f}"] if lead > 0.01 else []) + \
          ([f"stop_mode=clone:stop_duration={hold:.3f}"] if hold > 0.01 else [])
    if pad:
        vf += ",tpad=" + ":".join(pad)
    shown = [seg for seg in segments if seg["show"]]
    if shown:
        # a bare file name with ffmpeg run in that folder: no Windows drive letters or backslashes to escape
        ass = dest.with_name(re.sub(r"[^A-Za-z0-9_-]", "_", dest.stem) + ".ass")
        write_ass(shown, cfg, ass)
        vf += f",ass={ass.name}"

    # every piece of sound with the moment it starts; they never overlap, so mixing is just layering
    pieces: list[tuple[str, float]] = []

    def add_input(path: Path) -> str:
        cmd.extend(["-i", str(path.resolve())])
        return f"{cmd.count('-i') - 1}:a:0"

    for seg in segments:
        if seg["audio"] is not None:
            pieces.append((add_input(seg["audio"]), seg["start"]))
    main_start = (heard["main_start"] if heard else 0.0) or 0.0
    if line is not None:
        pieces.append((add_input(line), main_start))
    elif info["has_audio"]:
        pieces.append(("0:a:0", lead))
    elif sound is not None and probe(sound)["has_audio"]:
        pieces.append((add_input(sound), lead))
    if not pieces:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        graph, amap = f"[0:v:0]{vf}[v]", f"{cmd.count('-i') - 1}:a:0"
    else:
        chains = [f"[{ref}]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                  f"adelay={round(start * 1000)}:all=1[a{i}]" for i, (ref, start) in enumerate(pieces)]
        mix = "".join(f"[a{i}]" for i in range(len(pieces)))
        mix += f"amix=inputs={len(pieces)}:normalize=0:dropout_transition=0,apad[a]" if len(pieces) > 1 else "apad[a]"
        graph, amap = ";".join([f"[0:v:0]{vf}[v]", *chains, mix]), "[a]"
    tmp = dest.with_name(dest.stem + ".part.mp4")
    # an explicit length, not -shortest: with padded audio, recent FFmpeg builds overshoot the picture
    cmd += ["-filter_complex", graph, "-map", "[v]", "-map", amap, "-c:v", "libx264", "-crf", "18", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-t", f"{length:.3f}", str(tmp)]
    _run(cmd, cwd=dest.parent)
    tmp.replace(dest)


def _srt_time(t: float) -> str:
    ms = max(0, round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(cues: list[tuple[float, float, str]], dest: Path) -> None:
    """Subtitle file for the whole movie: every spoken line, caption and thought with its timing."""
    blocks = [f"{i}\n{_srt_time(a)} --> {_srt_time(max(b, a + 0.5))}\n{text}\n"
              for i, (a, b, text) in enumerate(sorted(cues), start=1)]
    dest.write_text("\n".join(blocks), encoding="utf-8")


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
    stamp = f"{cfg.width}x{cfg.height}@{cfg.fps}" + ("" if cfg.smooth_low_fps else " repeat")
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
    cues: list[tuple[float, float, str]] = []
    at = 0.0  # where the current shot starts in the finished movie
    concat = cfg.work_dir / "concat.txt"
    with open(concat, "w", encoding="utf-8") as f:
        for i, (s, src) in enumerate(clips, start=1):
            dest = cfg.normalized_dir / f"{s['shot_id']}.mp4"
            own = probe(clip_path(cfg, s))["has_audio"]
            # a clip that already talks (LTX speaking in the character's voice) keeps its own sound
            line = None if own else voice.voice_path(cfg, s)
            talks = own and bool(voice.text_of(s, "line"))
            heard = voice.plan_audio(cfg, s, probe(src)["video"], talks, line)
            stamp = f"{line.name}:{line.stat().st_mtime_ns}" if line else ""
            if heard["segments"]:  # shots without captions or thoughts keep the stamp they always had
                stamp += "|" + json.dumps([[g["kind"], g["text"], g["audio"].stat().st_mtime_ns if g["audio"] else 0, g["show"]]
                                           for g in heard["segments"]])
            if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime or lines_used.get(s["shot_id"], "") != stamp:
                extras = [f"{voice.speaker_of(cfg, s)}'s line"] * bool(line) + [g["kind"] for g in heard["segments"]]
                retime, how = retime_filter(cfg, frame_rate(src))
                print(f"[conform {i}/{len(clips)}] {src.name}" + (" + " + ", ".join(extras) if extras else "")
                      + (f" ({how})" if how else ""))
                normalize_clip(src, dest, cfg, line, clip_path(cfg, s) if src != clip_path(cfg, s) else None,
                               heard if heard["segments"] else None, retime)
                lines_used[s["shot_id"]] = stamp
                lines_file.write_text(json.dumps(lines_used), encoding="utf-8")
            length = probe(dest)["duration"]
            entries.append((dest.name, length))
            for g in heard["segments"]:
                cues.append((at + g["start"], at + g["end"], f"<i>{g['text']}</i>" if g["kind"] == "thought" else g["text"]))
            if voice.text_of(s, "line") and (talks or line):
                who = str(s.get("speaker") or voice.speaker_of(cfg, s) or "").strip()
                start = at + (heard["main_start"] or 0.0)
                end = start + (voice.seconds(line) or 0.0) if line else at + length
                cues.append((start, min(end, at + length), (f"{who.upper()}: " if who else "") + voice.text_of(s, "line")))
            at += length
            escaped = dest.resolve().as_posix().replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    movie = cfg.output_dir / f"{name}.mp4"
    _run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
          "-c", "copy", "-movflags", "+faststart", str(movie)])
    write_edl(entries, cfg.fps, cfg.output_dir / f"{name}.edl", name)
    write_srt(cues, cfg.output_dir / f"{name}.srt")
    total = sum(d for _, d in entries)
    print(f"[assemble] {len(entries)} clips, {int(total // 60)}m{total % 60:04.1f}s -> {movie}")
    print(f"[assemble] EDL for DaVinci Resolve -> {cfg.output_dir / (name + '.edl')}")
    print(f"[assemble] Subtitles ({len(cues)} lines, captions and thoughts) -> {cfg.output_dir / (name + '.srt')}")
    return movie
