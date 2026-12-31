"""Stage 2: shot_list.json -> widescreen frames -> video clips, via ComfyUI."""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path

from . import comfy, reframe, refs, voice
from .config import Config
from .plan import load_shots

# required and optional node titles per workflow
TITLES = {
    "clean": (("INPUT_PANEL", "OUTPUT_IMAGE"), ("POSITIVE_PROMPT", "NEGATIVE_PROMPT")),
    "outpaint": (("INPUT_PANEL", "OUTPUT_IMAGE"), ("POSITIVE_PROMPT", "NEGATIVE_PROMPT", "OUTPAINT_PAD")),
    "restyle": (("INPUT_IMAGE", "OUTPUT_IMAGE"), ("POSITIVE_PROMPT", "NEGATIVE_PROMPT")),
    "wan_i2v": (("INPUT_IMAGE", "POSITIVE_PROMPT", "OUTPUT_VIDEO"), ("NEGATIVE_PROMPT", "FRAME_COUNT", "DURATION")),
    "wan_flf": (("FIRST_FRAME", "LAST_FRAME", "POSITIVE_PROMPT", "OUTPUT_VIDEO"), ("NEGATIVE_PROMPT", "FRAME_COUNT", "DURATION")),
    "ltx": (("INPUT_IMAGE", "POSITIVE_PROMPT", "OUTPUT_VIDEO"), ("NEGATIVE_PROMPT", "FRAME_COUNT", "DURATION", "VOICE_SAMPLE")),
    "tts": (("TTS_TEXT", "VOICE_SAMPLE", "OUTPUT_AUDIO"), ()),
    "upscale": (("INPUT_VIDEO", "OUTPUT_VIDEO"), ()),
    "smooth": (("INPUT_VIDEO", "OUTPUT_VIDEO"), ()),
    "reveal": (("INPUT_IMAGE", "CHARACTER_REF", "OUTPUT_IMAGE"), ("POSITIVE_PROMPT", "NEGATIVE_PROMPT", "CHARACTER_REF_2")),
}


def check_workflow(cfg: Config, key: str) -> list[str]:
    """Return a list of problems with one workflow file (empty = fine)."""
    path = cfg.workflow_path(key)
    if not path.exists():
        return [f"{path} is missing"]
    try:
        wf = comfy.load_workflow(path)
        for title in TITLES[key][0]:
            comfy.find_node(wf, title)
    except comfy.ComfyError as e:
        return [f"{path.name}: {e}"]
    except ValueError as e:
        return [f"{path.name}: not valid JSON ({e})"]
    return []


# What the outpaint graph is told when the panel has to stay exactly as drawn.
OUTPAINT_STRICT = (
    "This picture has plain grey bars along its edges. Paint over the grey bars only, with more of the same "
    "background: continue the walls, floor, sky and furniture that touch them, in the same art style, colours and "
    "lighting. Do not change, move, resize or redraw anything in the rest of the picture. Do not add any people, "
    "characters, animals, text or new objects. No borders, no frame.")
OUTPAINT_STRICT_PADDED = (
    "Fill the empty area around the picture with more of the same background: continue the walls, floor, sky and "
    "furniture that touch it, in the same art style, colours and lighting. Do not change, move, resize or redraw "
    "the picture itself. Do not add any people, characters, animals, text or new objects. No borders, no frame.")
OUTPAINT_KEPT = 0.7  # reframe.same_picture() below this means the panel itself was redrawn


def frame_path(cfg: Config, shot: dict) -> Path:
    return cfg.frames_dir / f"{shot['shot_id']}.png"


def end_frame_path(cfg: Config, shot: dict) -> Path:
    """Where a shot ends when a character who is not in the panel comes into view: drawn from their reference."""
    return cfg.frames_dir / f"{shot['shot_id']}_end.png"


def clip_path(cfg: Config, shot: dict) -> Path:
    return cfg.clips_dir / f"{shot['shot_id']}.mp4"


def upscaled_path(cfg: Config, shot: dict) -> Path:
    return cfg.upscaled_dir / f"{shot['shot_id']}.mp4"


def smoothed_path(cfg: Config, shot: dict) -> Path:
    return cfg.smooth_dir / f"{shot['shot_id']}.mp4"


def smoothed_clip(cfg: Config, shot: dict) -> Path:
    """The clip with in-between frames added, if that was made from the current clip; else the clip."""
    clip, smooth = clip_path(cfg, shot), smoothed_path(cfg, shot)
    if clip.exists() and smooth.exists() and smooth.stat().st_mtime >= clip.stat().st_mtime:
        return smooth
    return clip


def final_clip(cfg: Config, shot: dict) -> Path:
    """The clip that goes into the movie: the upscaled one if it was made from the current (smoothed) clip."""
    best, up = smoothed_clip(cfg, shot), upscaled_path(cfg, shot)
    if best.exists() and up.exists() and up.stat().st_mtime >= best.stat().st_mtime:
        return up
    return best


def frame_rate(path: Path) -> float | None:
    """Frames per second of a video file, or None if it cannot be read."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                              "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip()
        num, _, den = out.partition("/")
        return float(num) / float(den or 1)
    except (OSError, subprocess.CalledProcessError, ValueError, ZeroDivisionError):
        return None


def shot_kind(shot: dict, has_next: bool, available: set[str], voiced: bool = False, lipsync: bool = False) -> str:
    """Which video workflow renders this shot.

    lipsync: the speaker has a voice clip and the LTX graph takes one, so LTX speaks the line in
    that voice. voiced: the line is read by the TTS graph instead and laid over the clip, so the
    shot must not go to LTX (which would invent a voice of its own)."""
    if lipsync:
        return "ltx"
    if shot.get("bridge_with_next") and has_next and "wan_flf" in available:
        return "wan_flf"
    if not voiced and shot.get("workflow_type") == "ltx_dialogue" and shot.get("dialogue_line") and "ltx" in available:
        return "ltx"
    return "wan_i2v"


def _with_style(cfg: Config, text: str) -> str:
    return f"{text.rstrip('. ')}. {cfg.style_prompt}" if cfg.style_prompt else text


def character_notes(cfg: Config, shot: dict) -> str:
    """What each character in the panel looks like: their fixed traits and the look they wear in this shot."""
    return " ".join(filter(None, (refs.describe(cfg, shot, name) for name in refs.shown(cfg, shot))))


def reveal_notes(cfg: Config, shot: dict) -> str:
    """Who comes into view during the shot without being in the panel, and what they look like."""
    names = refs.reveals(cfg, shot)
    if not names:
        return ""
    who = " and ".join(names)
    return " ".join(filter(None, [f"The camera then moves to bring {who} into view.",
                                  *(refs.describe(cfg, shot, name) for name in names)]))


def build_prompt(cfg: Config, shot: dict, kind: str, voice_clip: bool = False) -> str:
    prompt = shot["motion_prompt"]
    if notes := " ".join(filter(None, [character_notes(cfg, shot), reveal_notes(cfg, shot)])):
        prompt = f"{prompt.rstrip('. ')}. {notes}"
    if kind != "ltx" and any(voice.text_of(shot, k) for k in voice.VOICEOVER_KINDS):
        # a caption or a thought is heard over the picture: nobody on screen may be seen saying it
        prompt = f"{prompt.rstrip('. ')}. Nobody is speaking, mouths stay closed"
    if kind == "ltx":
        # The picture only talks if the prompt says so: a description of the camera and the mood alone
        # gives the right sound over a closed mouth.
        chars = [str(c).strip() for c in shot.get("characters") or [] if str(c).strip()]
        who = str(shot.get("speaker") or "").strip() or (chars[0] if len(chars) == 1 else "The character who speaks")
        prompt = (f"{prompt.rstrip('. ')}. {who} is talking the whole time: the mouth opens and closes naturally, "
                  "lips and jaw moving in time with every word")
    if kind == "ltx" and voice_clip:
        # the tagged prompt of LTX ID-LoRA graphs, which speak the line in a reference voice
        manner = shot.get("speaker_voice") or "clear natural speaking voice"
        return (f"[VISUAL]: {_with_style(cfg, prompt)}\n[SPEECH]: {shot['dialogue_line']}\n"
                f"[SOUNDS]: {manner.rstrip('. ')}, quiet room tone, no music.")
    if kind == "ltx":
        how = shot.get("speaker_voice") or "natural voice"
        prompt = f"{prompt.rstrip('. ')}. {who} says in a {how}: \"{shot['dialogue_line']}\""
    return _with_style(cfg, prompt)


def _clean_panel(cfg: Config, client: comfy.ComfyClient, template: dict, shot: dict) -> Path:
    """Run the text-removal workflow on a panel (cached). Returns the cleaned image path."""
    dest = cfg.clean_dir / f"{shot['shot_id']}.png"
    panel = Path(shot["panel_path"])
    if dest.exists() and dest.stat().st_mtime >= panel.stat().st_mtime:
        return dest
    wf = copy.deepcopy(template)
    comfy.set_image(wf, "INPUT_PANEL", client.upload_image(panel, f"directorai_{shot['shot_id']}_raw.png"))
    comfy.set_text(wf, "POSITIVE_PROMPT", cfg.clean_prompt, required=False)
    comfy.randomize_seeds(wf)
    outputs = client.run(wf)
    client.download(comfy.pick_output(outputs, comfy.find_node(wf, "OUTPUT_IMAGE"), want_video=False), dest)
    return dest


def _restyle_frame(cfg: Config, client: comfy.ComfyClient, template: dict, shot: dict) -> None:
    """Redraw a finished 16:9 frame in the target animation style. The unstyled frame is removed on failure."""
    dest = frame_path(cfg, shot)
    tmp = dest.with_name(dest.stem + "_styled.png")
    try:
        wf = copy.deepcopy(template)
        comfy.set_image(wf, "INPUT_IMAGE", client.upload_image(dest, f"directorai_{shot['shot_id']}_unstyled.png"))
        prompt = " ".join(filter(None, [cfg.restyle_prompt, character_notes(cfg, shot)]))
        comfy.set_text(wf, "POSITIVE_PROMPT", prompt, required=False)
        comfy.set_text(wf, "NEGATIVE_PROMPT", cfg.negative_prompt, required=False)
        comfy.randomize_seeds(wf)
        outputs = client.run(wf)
        client.download(comfy.pick_output(outputs, comfy.find_node(wf, "OUTPUT_IMAGE"), want_video=False), tmp)
        reframe.cover_exact(tmp, cfg.width, cfg.height)
        tmp.replace(dest)
    except BaseException:
        dest.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
        raise


def _make_frame(cfg: Config, client: comfy.ComfyClient | None, template: dict | None, shot: dict,
                clean_template: dict | None = None) -> None:
    dest = frame_path(cfg, shot)
    panel = Path(shot["panel_path"])
    if clean_template is not None:
        panel = _clean_panel(cfg, client, clean_template, shot)
    if cfg.reframe == "blur":
        reframe.blur_fill(panel, dest, cfg.width, cfg.height)
        return
    fitted = cfg.frames_dir / f"{shot['shot_id']}_fit.png"
    canvas = cfg.frames_dir / f"{shot['shot_id']}_canvas.png"
    tmp = dest.with_name(dest.stem + "_dl.png")
    left, top, right, bottom = reframe.fit_inside(panel, fitted, cfg.width, cfg.height)
    try:
        if left + top + right + bottom == 0:  # already the right shape
            fitted.replace(dest)
            return
        strict = cfg.frame_adherence == "strict"
        wf = copy.deepcopy(template)
        pads_itself = comfy.find_node(wf, "OUTPAINT_PAD", required=False) is not None
        source = fitted
        if strict and not pads_itself:
            # the graph gets the frame at its final shape with grey bars to paint over, so it has no
            # reason to zoom out or rearrange the picture
            reframe.pad_canvas(fitted, canvas, cfg.width, cfg.height, left, top)
            source = canvas
        comfy.set_image(wf, "INPUT_PANEL", client.upload_image(source, f"directorai_{shot['shot_id']}_panel.png"))
        comfy.set_padding(wf, left, top, right, bottom)
        if strict:
            prompt = OUTPAINT_STRICT if source == canvas else OUTPAINT_STRICT_PADDED
            if not comfy.set_text(wf, "POSITIVE_PROMPT", prompt, required=False):
                comfy.set_untitled_prompt(wf, prompt)
        else:
            comfy.set_text(wf, "POSITIVE_PROMPT", _with_style(
                cfg, "Seamless continuation of the scene and background, same art style, no text"), required=False)
        comfy.set_text(wf, "NEGATIVE_PROMPT", cfg.negative_prompt, required=False)
        kept = 0.0
        for _ in range(2 if strict else 1):
            comfy.randomize_seeds(wf)
            outputs = client.run(wf)
            client.download(comfy.pick_output(outputs, comfy.find_node(wf, "OUTPUT_IMAGE"), want_video=False), tmp)
            reframe.cover_exact(tmp, cfg.width, cfg.height)
            if not strict:
                tmp.replace(dest)
                return
            kept = reframe.same_picture(tmp, fitted, left, top)
            if kept >= OUTPAINT_KEPT:
                reframe.lock_panel(tmp, fitted, left, top, right, bottom)
                tmp.replace(dest)
                return
        print(f"  ! the outpaint graph redrew the panel instead of only adding picture around it "
              f"(match {kept:.0%}, twice). Used blurred edges for this shot so the panel stays as drawn.")
        reframe.blur_fill(panel, dest, cfg.width, cfg.height)
    finally:
        for scrap in (fitted, canvas, tmp):
            scrap.unlink(missing_ok=True)


def reveal_sheets(cfg: Config, shot: dict) -> list[tuple[str, Path]]:
    """(name, reference picture) of each character who comes into view and has a picture to draw them from."""
    hits = [(name, refs.sheet(cfg, name, refs.look_of(cfg, shot, name))) for name in refs.reveals(cfg, shot)]
    return [(name, path) for name, path in hits if path]


def _make_end_frame(cfg: Config, client: comfy.ComfyClient, template: dict, shot: dict) -> None:
    """Draw where the shot ends: the same scene, with the camera now on the character(s) coming into view."""
    sheets = reveal_sheets(cfg, shot)
    two = comfy.find_node(template, "CHARACTER_REF_2", required=False) is not None
    sheets = sheets[:2 if two else 1]
    dest, sid = end_frame_path(cfg, shot), shot["shot_id"]
    wf = copy.deepcopy(template)
    comfy.set_image(wf, "INPUT_IMAGE", client.upload_image(frame_path(cfg, shot), f"directorai_{sid}.png"))
    names = [client.upload_image(path, f"directorai_ref_{refs.file_stem(name, refs.look_of(cfg, shot, name))}{path.suffix.lower()}")
             for name, path in sheets]
    comfy.set_image(wf, "CHARACTER_REF", names[0])
    if two:  # a slot with nobody for it shows the first character again, which changes nothing
        comfy.set_image(wf, "CHARACTER_REF_2", names[-1])
    who = " and ".join(name for name, _ in sheets)
    pictures = " ".join(f"Picture {i} is the character sheet of {name}." for i, (name, _) in enumerate(sheets, start=2))
    looks = " ".join(filter(None, (refs.describe(cfg, shot, name) for name, _ in sheets)))
    comfy.set_text(wf, "POSITIVE_PROMPT", _with_style(cfg, (
        f"Picture 1 is a frame from an animated film. {pictures} Draw the same scene a moment later, after the "
        f"camera has moved to show {who}, drawn exactly as on the character sheet: same face, hair, build, outfit "
        f"and colours. Keep the setting, lighting and art style of picture 1. One single film frame filling the "
        f"whole picture, not a character sheet, no text. {looks}").strip()), required=False)
    comfy.set_text(wf, "NEGATIVE_PROMPT", cfg.negative_prompt, required=False)
    comfy.randomize_seeds(wf)
    outputs = client.run(wf)
    tmp = dest.with_name(dest.stem + "_dl.png")
    client.download(comfy.pick_output(outputs, comfy.find_node(wf, "OUTPUT_IMAGE"), want_video=False), tmp)
    reframe.cover_exact(tmp, cfg.width, cfg.height)
    tmp.replace(dest)


def _make_clip(cfg: Config, client: comfy.ComfyClient, template: dict, shot: dict, nxt: dict | None, kind: str,
               min_seconds: float = 0.0, voice_clip: str | None = None, last: Path | None = None) -> None:
    wf = copy.deepcopy(template)
    sid = shot["shot_id"]
    first = client.upload_image(frame_path(cfg, shot), f"directorai_{sid}.png")
    if kind == "wan_flf":
        comfy.set_image(wf, "FIRST_FRAME", first)
        last, name = (last, f"directorai_{sid}_end.png") if last else (frame_path(cfg, nxt), f"directorai_{nxt['shot_id']}.png")
        comfy.set_image(wf, "LAST_FRAME", client.upload_image(last, name))
    else:
        comfy.set_image(wf, "INPUT_IMAGE", first)
    comfy.set_text(wf, "POSITIVE_PROMPT", build_prompt(cfg, shot, kind, voice_clip is not None))
    if voice_clip is not None:
        comfy.set_audio(wf, "VOICE_SAMPLE", voice_clip)
    comfy.set_text(wf, "NEGATIVE_PROMPT", cfg.negative_prompt, required=False)
    seconds = max(float(shot.get("duration_s") or cfg.default_duration), min_seconds)
    if kind == "ltx":
        comfy.set_frame_count(wf, comfy.snap_frames(seconds, cfg.ltx_fps, cfg.ltx_frame_step))
    else:
        comfy.set_frame_count(wf, comfy.snap_frames(seconds, cfg.wan_fps, cfg.wan_frame_step))
    comfy.set_duration(wf, seconds)
    comfy.randomize_seeds(wf)
    outputs = client.run(wf)
    client.download(comfy.pick_output(outputs, comfy.find_node(wf, "OUTPUT_VIDEO"), want_video=True), clip_path(cfg, shot))


def _video_pass(cfg: Config, client: comfy.ComfyClient, template: dict, shot: dict, src: Path, dest: Path) -> None:
    """Run one clip through a video-in, video-out graph (smooth motion, upscale)."""
    wf = copy.deepcopy(template)
    name = client.upload_file(src, f"directorai_{shot['shot_id']}.mp4", "video/mp4")
    comfy.set_video(wf, "INPUT_VIDEO", name)
    comfy.randomize_seeds(wf)
    outputs = client.run(wf)
    tmp = dest.with_name(dest.stem + "_dl.mp4")
    client.download(comfy.pick_output(outputs, comfy.find_node(wf, "OUTPUT_VIDEO"), want_video=True), tmp)
    tmp.replace(dest)


def run_clean(cfg: Config, only: set[str] | None = None, frames: bool = False) -> int:
    """Remove the lettering from every panel that has no cleaned copy yet, without rendering any video.

    With frames=True the 16:9 frames are made too. render does both by itself; this is for looking
    at the pictures first. Returns the number of failures.
    """
    shots = [s for s in load_shots(cfg.shot_list_path) if not only or s["shot_id"] in only]
    has_clean = cfg.workflow_path("clean").exists()
    if not has_clean and not frames:
        raise RuntimeError(f"{cfg.workflow_path('clean')} is missing: add the 'Remove word bubbles' graph first.")
    problems = check_workflow(cfg, "clean") if has_clean else []
    if frames and cfg.reframe == "outpaint":
        problems += check_workflow(cfg, "outpaint")
    if problems:
        raise RuntimeError("Workflow problems:\n  " + "\n  ".join(problems))
    template = comfy.load_workflow(cfg.workflow_path("clean")) if has_clean else None
    outpaint = comfy.load_workflow(cfg.workflow_path("outpaint")) if frames and cfg.reframe == "outpaint" else None
    cfg.clean_dir.mkdir(parents=True, exist_ok=True)
    cfg.frames_dir.mkdir(parents=True, exist_ok=True)
    client = comfy.ComfyClient(cfg.comfy_server, cfg.comfy_timeout)
    try:
        client.ping()
    except Exception as e:
        raise RuntimeError(f"Cannot reach ComfyUI at {cfg.comfy_server}. Is it running? ({e.__class__.__name__})") from e
    failed = 0
    for i, s in enumerate(shots, start=1):
        print(f"[{'frame' if frames else 'clean'} {i}/{len(shots)}] {s['shot_id']}")
        try:
            if not frames:
                _clean_panel(cfg, client, template, s)
            elif not frame_path(cfg, s).exists():
                _make_frame(cfg, client, outpaint, s, template)
        except (comfy.ComfyError, ValueError, OSError) as e:
            failed += 1
            print(f"  ! {e}")
    print(f"[{'frame' if frames else 'clean'}] done, {failed} failed. Cleaned panels are in {cfg.clean_dir}/"
          + (f", 16:9 frames in {cfg.frames_dir}/" if frames else ""))
    return failed


def run_render(cfg: Config, only: set[str] | None = None) -> int:
    """Render every missing frame and clip. Returns the number of failed shots."""
    shots = load_shots(cfg.shot_list_path)
    selected = [s for s in shots if not only or s["shot_id"] in only]
    if only and len(selected) != len(only):
        missing = only - {s["shot_id"] for s in selected}
        raise ValueError(f"Unknown shot id(s): {', '.join(sorted(missing))}")
    cfg.frames_dir.mkdir(parents=True, exist_ok=True)
    cfg.clips_dir.mkdir(parents=True, exist_ok=True)

    problems = check_workflow(cfg, "wan_i2v")
    if cfg.reframe == "outpaint":
        problems += check_workflow(cfg, "outpaint")
    if problems:
        raise RuntimeError("Workflow problems:\n  " + "\n  ".join(problems))
    templates = {"wan_i2v": comfy.load_workflow(cfg.workflow_path("wan_i2v"))}
    if cfg.reframe == "outpaint":
        templates["outpaint"] = comfy.load_workflow(cfg.workflow_path("outpaint"))
    if not cfg.workflow_path("clean").exists():
        print(f"[render] {cfg.workflow_path('clean').name} not present: speech bubbles stay in the frames.")
    elif errs := check_workflow(cfg, "clean"):
        raise RuntimeError("Workflow problems:\n  " + "\n  ".join(errs))
    else:
        templates["clean"] = comfy.load_workflow(cfg.workflow_path("clean"))
        cfg.clean_dir.mkdir(parents=True, exist_ok=True)
    if cfg.workflow_path("restyle").exists():
        if errs := check_workflow(cfg, "restyle"):
            raise RuntimeError("Workflow problems:\n  " + "\n  ".join(errs))
        templates["restyle"] = comfy.load_workflow(cfg.workflow_path("restyle"))
    for key, wanted_by in (("wan_flf", "bridged"), ("ltx", "dialogue")):
        if not cfg.workflow_path(key).exists():
            print(f"[render] {cfg.workflow_path(key).name} not present: {wanted_by} shots fall back to plain Wan I2V.")
        elif errs := check_workflow(cfg, key):
            raise RuntimeError("Workflow problems:\n  " + "\n  ".join(errs))
        else:
            templates[key] = comfy.load_workflow(cfg.workflow_path(key))

    if cfg.workflow_path("upscale").exists():
        if errs := check_workflow(cfg, "upscale"):
            raise RuntimeError("Workflow problems:\n  " + "\n  ".join(errs))
        templates["upscale"] = comfy.load_workflow(cfg.workflow_path("upscale"))
        cfg.upscaled_dir.mkdir(parents=True, exist_ok=True)
    if cfg.workflow_path("smooth").exists():
        if errs := check_workflow(cfg, "smooth"):
            raise RuntimeError("Workflow problems:\n  " + "\n  ".join(errs))
        templates["smooth"] = comfy.load_workflow(cfg.workflow_path("smooth"))
        cfg.smooth_dir.mkdir(parents=True, exist_ok=True)
    if cfg.workflow_path("tts").exists():
        if errs := check_workflow(cfg, "tts"):
            raise RuntimeError("Workflow problems:\n  " + "\n  ".join(errs))
        templates["tts"] = comfy.load_workflow(cfg.workflow_path("tts"))
    elif cfg.voices:
        tts = cfg.workflow_path("tts").name
        if "ltx" in templates and comfy.find_node(templates["ltx"], "VOICE_SAMPLE", required=False) is not None:
            print(f"[render] Spoken lines are said in the characters' voice clips by the dialogue graph. "
                  f"{tts} not present: captions and thoughts are not read aloud.")
        else:
            print(f"[render] {tts} not present: the character voice clips are not used.")

    if cfg.workflow_path("reveal").exists():
        if errs := check_workflow(cfg, "reveal"):
            raise RuntimeError("Workflow problems:\n  " + "\n  ".join(errs))
        templates["reveal"] = comfy.load_workflow(cfg.workflow_path("reveal"))

    client = comfy.ComfyClient(cfg.comfy_server, cfg.comfy_timeout)
    try:
        client.ping()
    except Exception as e:
        raise RuntimeError(f"Cannot reach ComfyUI at {cfg.comfy_server}. Is it running? ({e.__class__.__name__})") from e

    failed: dict[str, str] = {}
    nxt_of = {s["shot_id"]: (shots[i + 1] if i + 1 < len(shots) else None) for i, s in enumerate(shots)}
    # an LTX graph with a VOICE_SAMPLE node speaks the line itself, lip-synced, in the character's voice
    ltx_speaks = "ltx" in templates and comfy.find_node(templates["ltx"], "VOICE_SAMPLE", required=False) is not None
    lipsync = {s["shot_id"]: ltx_speaks and voice.wanted(cfg, s) is not None for s in shots}
    voiced = {s["shot_id"]: "tts" in templates and not lipsync[s["shot_id"]] and voice.wanted(cfg, s) is not None
              for s in shots}
    kinds = {s["shot_id"]: shot_kind(s, nxt_of[s["shot_id"]] is not None, set(templates), voiced[s["shot_id"]],
                                     lipsync[s["shot_id"]]) for s in shots}

    # A character who comes into view without being in the panel is drawn from their reference picture
    # as the shot's last frame, and the first/last-frame graph moves the camera there. Everywhere else
    # they are only described in words, which a video model follows loosely.
    ends = {s["shot_id"]: kinds[s["shot_id"]] != "ltx" and {"reveal", "wan_flf"} <= set(templates) and bool(reveal_sheets(cfg, s))
            for s in shots}
    kinds.update({sid: "wan_flf" for sid, end in ends.items() if end})
    worded = [s for s in selected if refs.reveals(cfg, s) and not ends[s["shot_id"]]]
    if worded:
        why = sorted({"it is a spoken-dialogue shot" if kinds[s["shot_id"]] == "ltx"
                      else f"{cfg.workflow_path('reveal').name} is not present" if "reveal" not in templates
                      else f"{cfg.workflow_path('wan_flf').name} is not present" if "wan_flf" not in templates
                      else "they have no reference picture" for s in worded})
        print(f"[render] {len(worded)} shot(s) bring in a character who is not in the panel using the prompt only, "
              f"not their reference picture ({'; '.join(why)}): {', '.join(s['shot_id'] for s in worded[:6])}"
              + (" ..." if len(worded) > 6 else ""))

    # Pass 0: spoken lines, each in its character's voice. Done first so clips can be made long enough.
    voice_failed: dict[str, str] = {}
    todo = [s for s in selected if voiced[s["shot_id"]] and voice.voice_path(cfg, s) is None]
    uploaded: dict[str, str] = {}
    for i, s in enumerate(todo, start=1):
        print(f"[voice {i}/{len(todo)}] {s['shot_id']} ({voice.speaker_of(cfg, s)})")
        try:
            voice.make_voice(cfg, client, templates["tts"], s, uploaded)
        except (comfy.ComfyError, OSError) as e:
            voice_failed[s["shot_id"]] = f"voice: {e}"
            print(f"  ! {e}")

    # Captions and thoughts, in the narrator's and the thinker's voice. They never move a mouth.
    todo = [(s, k) for s in selected for k in voice.VOICEOVER_KINDS
            if "tts" in templates and voice.wanted(cfg, s, k) is not None and voice.voice_path(cfg, s, k) is None]
    for i, (s, k) in enumerate(todo, start=1):
        print(f"[voice-over {i}/{len(todo)}] {s['shot_id']} {k} ({voice.voice_of(cfg, s, k)})")
        try:
            voice.make_voice(cfg, client, templates["tts"], s, uploaded, k)
        except (comfy.ComfyError, OSError) as e:
            voice_failed[f"{s['shot_id']} {k}"] = f"voice-over: {e}"
            print(f"  ! {e}")
    unvoiced = [f"{s['shot_id']} {k}" for s in selected for k in voice.VOICEOVER_KINDS
                if voice.text_of(s, k) and voice.voice_path(cfg, s, k) is None and f"{s['shot_id']} {k}" not in voice_failed]
    if unvoiced:
        why = ("there is no 'Character voices' graph" if "tts" not in templates
               else f"'{cfg.narrator}' or the thinking character has no voice clip")
        what = "left out of the movie" if cfg.voiceover_text == "never" else "shown as on-screen text instead"
        shown = ", ".join(unvoiced[:6]) + (" ..." if len(unvoiced) > 6 else "")
        print(f"[render] {len(unvoiced)} caption(s) / thought(s) have no voice because {why}: {what} ({shown}).")

    # Pass 1: widescreen frames. A bridged shot also needs the next shot's frame.
    need_frames = {s["shot_id"]: s for s in selected if not clip_path(cfg, s).exists()}
    for s in list(need_frames.values()):
        if kinds[s["shot_id"]] == "wan_flf" and not ends[s["shot_id"]]:
            need_frames.setdefault(nxt_of[s["shot_id"]]["shot_id"], nxt_of[s["shot_id"]])
    todo = [s for s in shots if s["shot_id"] in need_frames and not frame_path(cfg, s).exists()]
    for i, s in enumerate(todo, start=1):
        print(f"[frame {i}/{len(todo)}] {s['shot_id']} ({'clean + ' if 'clean' in templates else ''}{cfg.reframe})")
        try:
            _make_frame(cfg, client, templates.get("outpaint"), s, templates.get("clean"))
            if "restyle" in templates:
                _restyle_frame(cfg, client, templates["restyle"], s)
        except (comfy.ComfyError, ValueError, OSError) as e:
            failed[s["shot_id"]] = f"frame: {e}"
            print(f"  ! {e}")

    todo = [s for s in selected if ends[s["shot_id"]] and not clip_path(cfg, s).exists()
            and s["shot_id"] not in failed and not end_frame_path(cfg, s).exists()]
    for i, s in enumerate(todo, start=1):
        print(f"[end picture {i}/{len(todo)}] {s['shot_id']} ({', '.join(n for n, _ in reveal_sheets(cfg, s))} from reference)")
        try:
            _make_end_frame(cfg, client, templates["reveal"], s)
        except (comfy.ComfyError, ValueError, OSError) as e:
            failed[s["shot_id"]] = f"end picture: {e}"
            print(f"  ! {e}")

    # Pass 2: clips, grouped by model so ComfyUI swaps checkpoints as rarely as possible.
    pending = [s for s in selected if not clip_path(cfg, s).exists() and s["shot_id"] not in failed]
    done = 0
    for kind in ("wan_i2v", "wan_flf", "ltx"):
        for s in (p for p in pending if kinds[p["shot_id"]] == kind):
            done += 1
            sid, nxt = s["shot_id"], nxt_of[s["shot_id"]]
            print(f"[clip {done}/{len(pending)}] {sid} ({kind})")
            if kind == "ltx" and voice.text_of(s, "line"):
                who = voice.speaker_of(cfg, s)
                if lipsync[sid]:
                    print(f"  spoken in {who}'s voice clip ({Path(cfg.voices[who]).name})")
                elif who:
                    print(f"  ! NOT in {who}'s voice: the Spoken dialogue graph has no node titled VOICE_SAMPLE, "
                          "so it cannot take a voice clip and invents a voice.")
                else:
                    named = str(s.get("speaker") or "").strip()
                    print("  ! NOT in a character's voice: " + (f"'{named}' has no voice clip on Setup." if named else
                          "the shot has no Speaker set (and not exactly one character ticked), so nobody's voice clip was chosen."))
            if kind == "wan_flf" and not ends[sid] and not frame_path(cfg, nxt).exists():
                failed[sid] = f"clip: frame of {nxt['shot_id']} (bridge target) is missing"
                print(f"  ! {failed[sid]}")
                continue
            try:
                line = voice.voice_path(cfg, s) if voiced[sid] else None
                # room for everything that is heard over a silent clip (caption, thought, voiced line),
                # within what the video model handles in one clip; assemble holds the last frame for the
                # rest. A clip that talks by itself only needs its own line: captions wait on its first frame.
                heard = voice.plan_audio(cfg, s, 0.0, False, line)
                need = min(10.0, heard["length"] + 0.1) if kind != "ltx" and (line or heard["segments"]) else 0.0
                sample = voice.upload_sample(cfg, client, voice.speaker_of(cfg, s), uploaded, excerpt=True) if lipsync[sid] else None
                if lipsync[sid]:
                    said, given = voice.reading_seconds(s["dialogue_line"]), float(s.get("duration_s") or cfg.default_duration)
                    if given > said + 3:
                        print(f"  note: the line takes about {said:.0f} s to say but the shot is {given:.0f} s long. "
                              "The model tends to fill spare time with made-up words: shorten the shot if it does.")
                _make_clip(cfg, client, templates[kind], s, nxt, kind, need, sample,
                           end_frame_path(cfg, s) if ends[sid] else None)
            except (comfy.ComfyError, OSError) as e:
                failed[sid] = f"clip: {e}"
                print(f"  ! {e}")

    # Pass 3: in-between frames for clips generated slower than the movie plays (Wan makes 16 a second).
    # Before upscaling: fewer pixels to work on, and the upscaled clip is then smooth too. A clip already
    # at the movie's rate is left alone, so a talking clip is never retimed.
    if "smooth" in templates:
        todo = []
        for s in selected:
            if clip_path(cfg, s).exists() and smoothed_clip(cfg, s) == clip_path(cfg, s):
                rate = frame_rate(clip_path(cfg, s))
                if rate and rate < cfg.fps - 0.5:
                    todo.append((s, rate))
        for i, (s, rate) in enumerate(todo, start=1):
            print(f"[smooth {i}/{len(todo)}] {s['shot_id']} (generated at {rate:g} frames a second, the movie plays at {cfg.fps})")
            try:
                _video_pass(cfg, client, templates["smooth"], s, clip_path(cfg, s), smoothed_path(cfg, s))
            except (comfy.ComfyError, OSError) as e:
                failed[s["shot_id"]] = f"smooth: {e}"
                print(f"  ! {e}")

    # Pass 4: upscale, after every clip, so the video and upscale models are each loaded once.
    if "upscale" in templates:
        todo = [s for s in selected if clip_path(cfg, s).exists() and final_clip(cfg, s) != upscaled_path(cfg, s)]
        for i, s in enumerate(todo, start=1):
            print(f"[upscale {i}/{len(todo)}] {s['shot_id']}")
            try:
                _video_pass(cfg, client, templates["upscale"], s, smoothed_clip(cfg, s), upscaled_path(cfg, s))
            except (comfy.ComfyError, OSError) as e:
                failed[s["shot_id"]] = f"upscale: {e}"
                print(f"  ! {e}")

    have = sum(1 for s in shots if clip_path(cfg, s).exists())
    print(f"[render] {have}/{len(shots)} clips on disk.")
    failed = {**voice_failed, **failed}
    if failed:
        print(f"[render] {len(failed)} shot(s) failed; re-run `directorai render` to retry them:")
        for sid, why in failed.items():
            print(f"  {sid}: {why}")
    return len(failed)
