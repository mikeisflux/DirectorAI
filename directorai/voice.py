"""Character voices: spoken lines, thoughts and captions are read by a TTS graph in a voice clip.

A spoken line is in its speaker's voice, a thought in its thinker's, a caption in the narrator's."""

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


# Text nobody on screen says out loud, in the order it is heard: a caption read by the narrator,
# then a character's thought in their own voice. Neither moves anyone's mouth.
VOICEOVER_KINDS = ("narration", "thought")
KINDS = ("line",) + VOICEOVER_KINDS
GAP = 0.25  # seconds of silence between two pieces of speech in one shot


def narrator_of(cfg: Config) -> str | None:
    """The narrator's name as written in the voices list, or None if the narrator has no voice clip."""
    return {name.lower(): name for name in cfg.voices}.get(str(cfg.narrator or "").strip().lower())


def thinker_of(cfg: Config, shot: dict) -> str | None:
    """Whose voice a thought is heard in: the shot's "thinker", else the only character in the shot."""
    names = {name.lower(): name for name in cfg.voices}
    thinker = str(shot.get("thinker") or "").strip()
    if not thinker:
        chars = [str(c).strip() for c in shot.get("characters") or []]
        thinker = chars[0] if len(chars) == 1 else ""
    return names.get(thinker.lower())


def text_of(shot: dict, kind: str) -> str:
    return str(shot.get("dialogue_line" if kind == "line" else kind) or "").strip()


def voice_of(cfg: Config, shot: dict, kind: str) -> str | None:
    return {"line": speaker_of, "thought": thinker_of}[kind](cfg, shot) if kind != "narration" else narrator_of(cfg)


def wanted(cfg: Config, shot: dict, kind: str = "line") -> dict | None:
    """What this shot's voice file of one kind has to be made from; None when there is nothing to voice."""
    line = text_of(shot, kind)
    name = voice_of(cfg, shot, kind)
    if not line or not name:
        return None
    sample = Path(cfg.voices[name])
    return {"line": line, "speaker": name, "sample": sample.as_posix(),
            "sample_mtime": sample.stat().st_mtime if sample.is_file() else None}


def _stem(shot_id: str, kind: str) -> str:
    return shot_id if kind == "line" else f"{shot_id}.{kind}"


def _meta_path(cfg: Config, shot: dict, kind: str = "line") -> Path:
    return cfg.voice_dir / f"{_stem(shot['shot_id'], kind)}.json"


def voice_path(cfg: Config, shot: dict, kind: str = "line") -> Path | None:
    """The finished voice file for this shot, if it still matches the text, speaker and voice clip."""
    want = wanted(cfg, shot, kind)
    if want is None:
        return None
    try:
        meta = json.loads(_meta_path(cfg, shot, kind).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    path = cfg.voice_dir / str(meta.get("file", ""))
    if {k: meta.get(k) for k in want} != want or not path.is_file():
        return None
    return path


def forget(cfg: Config, shot_id: str) -> None:
    """Delete every voice file of a shot: its spoken line, narration and thought."""
    for old in cfg.voice_dir.glob(f"{shot_id}.*"):
        old.unlink()


def _forget_kind(cfg: Config, shot_id: str, kind: str) -> None:
    stem = _stem(shot_id, kind)
    for ext in VOICE_EXTS + (".json",):
        (cfg.voice_dir / f"{stem}{ext}").unlink(missing_ok=True)


def reading_seconds(text: str) -> float:
    """How long on-screen text stays up, or how long unvoiced text is given, at a relaxed reading pace."""
    return round(max(2.0, len(text.split()) / 2.6 + 0.8), 2)


def plan_audio(cfg: Config, shot: dict, video_len: float, clip_talks: bool, line: Path | None) -> dict:
    """When each piece of speech and on-screen text happens within one shot.

    Captions and thoughts come first, one after the other. A clip that already talks (its mouth
    movement is locked to its own sound) waits on its first frame while they are heard ("lead");
    otherwise they simply play over the moving picture, with any separately voiced line after them,
    and the last frame is held if the words run longer than the picture.

    Returns {"segments": [{kind, text, audio, start, end, show}], "lead", "main_start", "length"}.
    """
    segments, t = [], 0.0
    for kind in VOICEOVER_KINDS:
        text = text_of(shot, kind)
        if not text:
            continue
        audio = voice_path(cfg, shot, kind)
        show = cfg.voiceover_text == "always" or (cfg.voiceover_text == "auto" and audio is None)
        if audio is None and not show:
            continue  # no voice for it and text switched off: it is left out
        dur = (seconds(audio) if audio else None) or reading_seconds(text)
        segments.append({"kind": kind, "text": text, "audio": audio, "start": round(t, 3), "end": round(t + dur, 3), "show": show})
        t += dur + GAP
    after = t if segments else 0.0
    if clip_talks:
        lead, main_start, length = after, after, after + video_len
    elif line is not None:
        lead, main_start = 0.0, after
        length = max(video_len, after + (seconds(line) or 0.0) + 0.3)
    else:
        lead, main_start = 0.0, None
        length = max(video_len, (segments[-1]["end"] + 0.3) if segments else 0.0)
    return {"segments": segments, "lead": round(lead, 3), "main_start": main_start, "length": round(length, 3)}


def seconds(path: Path) -> float | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, check=True).stdout
        return float(out.strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def upload_sample(cfg: Config, client: comfy.ComfyClient, name: str, uploaded: dict[str, str], excerpt: bool = False) -> str:
    """Put a character's voice clip on the ComfyUI side (once per run) and return its name there.

    excerpt: send only the short opening piece a dialogue graph wants as its voice reference."""
    sample = Path(cfg.voices[name])
    if not sample.is_file():
        raise comfy.ComfyError(f"the voice clip for {name} is missing: {sample}")
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    short = reference_excerpt(cfg, sample, slug) if excerpt else sample
    key = name if short == sample else f"{name}\0excerpt"
    if key not in uploaded:
        tag = "" if short == sample else "_ref"
        uploaded[key] = client.upload_file(short, f"directorai_voice_{slug}{tag}{short.suffix.lower()}")
    return uploaded[key]


def reference_excerpt(cfg: Config, sample: Path, slug: str) -> Path:
    """The first cfg.ltx_voice_seconds of speech in a voice clip, as a file of its own (kept between runs).

    Returns the clip itself when it is already short enough, or when it cannot be cut."""
    want = float(cfg.ltx_voice_seconds)
    have = seconds(sample)
    if want <= 0 or have is None or have <= want + 0.5:
        return sample
    dest = cfg.voice_dir / f"_ref_{slug}.flac"
    if dest.is_file() and dest.stat().st_mtime >= sample.stat().st_mtime and abs((seconds(dest) or 0) - want) < 0.3:
        return dest
    cfg.voice_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.stem + ".tmp.flac")
    try:  # skip any silence before the first word, then keep `want` seconds
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(sample), "-vn",
                        "-af", "silenceremove=start_periods=1:start_threshold=-45dB", "-t", f"{want:.2f}", str(tmp)],
                       check=True, capture_output=True)
        if (seconds(tmp) or 0) < min(want, 2.0):
            raise OSError("the cut came out empty")
        tmp.replace(dest)
    except (OSError, subprocess.CalledProcessError):
        tmp.unlink(missing_ok=True)
        return sample
    return dest


def make_voice(cfg: Config, client: comfy.ComfyClient, template: dict, shot: dict, uploaded: dict[str, str],
               kind: str = "line") -> Path:
    """Run the TTS graph for one piece of a shot. `uploaded` caches each voice clip's name on the ComfyUI side."""
    want = wanted(cfg, shot, kind)
    wf = copy.deepcopy(template)
    comfy.set_text(wf, "TTS_TEXT", want["line"])
    comfy.set_audio(wf, "VOICE_SAMPLE", upload_sample(cfg, client, want["speaker"], uploaded))
    # seeds stay as saved in the graph: the same seed keeps a character's delivery steadier from line to line
    outputs = client.run(wf)
    file = comfy.pick_audio(outputs, comfy.find_node(wf, "OUTPUT_AUDIO"))
    cfg.voice_dir.mkdir(parents=True, exist_ok=True)
    _forget_kind(cfg, shot["shot_id"], kind)
    dest = cfg.voice_dir / f"{_stem(shot['shot_id'], kind)}{Path(file['filename']).suffix.lower()}"
    client.download(file, dest)
    _meta_path(cfg, shot, kind).write_text(json.dumps({**want, "file": dest.name}), encoding="utf-8")
    return dest
