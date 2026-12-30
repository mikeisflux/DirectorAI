# DirectorAI

Turns comic pages and a script into a rough-cut movie by driving a local
[ComfyUI](https://github.com/comfyanonymous/ComfyUI) server.

```
input/ (pages + script)
   │  plan      panel detection (OpenCV) + shot direction (Ollama vision model)
   ▼
work/shot_list.json          ← review and edit this before spending GPU hours
   │  render    panel → 16:9 frame → video clip (Wan 2.2 I2V / FLF2V, LTX for dialogue)
   ▼
work/04_clips/shot_XXXX.mp4
   │  assemble  conform size / fps / audio, concatenate, write an EDL
   ▼
output/rough_cut.mp4 + rough_cut.edl
```

## Requirements

- Python 3.11+
- FFmpeg on PATH
- ComfyUI running locally, with video graphs that already work on your GPU
- [Ollama](https://ollama.com) with a vision model (only for `plan`)

## Setup

```bash
pip install -e .
```

```bash
ollama pull qwen2.5vl:7b
```

```bash
cp config.example.toml config.toml
```

Then:

1. Put your pages in `input/`: loose PNG/JPG/WebP files, a folder of them,
   `.cbz`, `.pdf`, or `.cbr` (`pip install -e ".[cbr]"` plus `unrar`/`7z`).
   Files are read in natural name order.
   A PDF, CBZ or CBR is treated as a whole book, so its first 2 pages (cover,
   inside cover) and last 2 pages (inside back cover, back cover) are skipped.
   Change `skip_front_pages` / `skip_back_pages` in `config.toml`, or pass
   `directorai plan --skip-front 1 --skip-back 0`; use 0 for a file with story
   pages only. Loose image files are never skipped.

   To leave out ad pages, list them in `skip_pages`. To mark double-page
   spreads, list the left-hand page of each in `spread_pages`. Both use the
   file's own page numbers (what a PDF viewer shows; page 1 is the front
   cover):

   ```toml
   skip_pages   = [12, 13, "27-28"]
   spread_pages = [8, 20]
   ```

   or for one run: `directorai plan --skip-pages 12 13 27-28 --spreads 8 20`.

   A spread's two pages are joined into one image before panel detection, so a
   spread with several panels running across both pages is cut into those
   panels, each whole. Facing pages whose artwork visibly runs across the fold
   are also joined automatically (`detect_spreads = true`), and a PDF page that
   is already double-width is treated as a spread. `plan` prints every page it
   skips and every spread it joins, and `work/01_pages/pages.json` lists the
   result; if the auto-detection joins something it should not, set
   `detect_spreads = false` and list the spreads yourself.

   With `PAGE n` headings in the script, page 1 is the first page that is kept,
   skipped pages are not counted, and a spread counts as two pages.
2. Put the script next to them as a Word `.docx`, `.txt` or `.md`. If it has `PAGE 1`,
   `PAGE 2` ... headings (`[PAGE 1]` works too), each panel is matched against its own page's text,
   and against its own `Panel 1`, `Panel 2` ... part when the script numbers as many panels as the page has;
   otherwise the script is aligned by position through the comic.
3. Export your ComfyUI graphs into `workflows/`; see
   [workflows/README.md](workflows/README.md).
4. Run `directorai check`.

## The app

```bash
directorai gui
```

This opens DirectorAI in your browser (it runs only on your own computer, at
`http://127.0.0.1:8600`). Run it from the folder you want your projects in. It
walks through four steps:

1. **Setup**: live status of FFmpeg, ComfyUI and Ollama; drag in your comic
   and script; drop each exported ComfyUI graph onto its slot and see at once
   whether its node titles are right; set the look and the character sheet.
2. **Pages**: thumbnails of every page. Set how many cover pages to drop, and
   click **Skip** on ad pages or **Spread** to join a page with the next one.
   Then **Find panels and write shots**.
3. **Shots**: one card per panel with its picture, prompt, dialogue, type,
   length and characters, all editable. Render everything, or render or redo a
   single shot and watch the clip right there.
4. **Movie**: build the rough cut and play it.

Progress and the full log are in the bar at the bottom, with a Stop button.
Everything the app does is saved to the same files the commands below use, so
you can mix the two freely. Saving settings from the app rewrites `config.toml`
without its comments.

### Character references

Under **Setup > Character references** each character gets a reference picture
(a turnaround sheet, or any clear full view), and a *look* for every other way
they appear: a change of clothes, a costume, a disguise. A look has its own
description and, if you have one, its own picture.

On the **Shots** step each shot says which look a character has, and who
**comes into view** without being in the panel (the camera pans to them, they
walk in). The look's description is added to the prompt of every shot the
character is in. The picture is used for characters who come into view: the
`reveal.json` graph draws them from it as the shot's last frame, and the
first/last-frame graph moves the camera there. Without those two graphs, and on
spoken-dialogue (LTX) shots, they are only described in words, which a video
model follows loosely. `render` says so in its log.

### Projects

Each comic is a project with a folder of its own. The **Project** list at the
top left switches between them; **New** starts an empty one and **Rename**
renames the open one.

```
config.toml              shared: ComfyUI, Ollama, the graphs, which project is open
workflows/               the exported ComfyUI graphs, used by every project
projects/
  my_comic/
    project.toml         this comic's settings: pages to skip, look, characters, voices
    input/               the comic and its script
    work/                01_pages, 02_panels, ... and shot_list.json
    output/              rough_cut.mp4 and its edit list
    voices/              the characters' voice clips
    references/          the characters' reference pictures
```

A new project takes over the look (style, size, frame rate) of the one that was
open and starts with no pages, characters or voices. A folder made before
projects existed (with `input/`, `work/`, `output/` and `voices/` next to
`config.toml`) is moved into a project of its own the first time the app
starts; nothing is re-rendered. Project names use letters, numbers, `-` and `_`.

On the command line, `directorai --project my_comic render` works on that
project; without `--project` it is the one last opened in the app. Paths such
as `work/shot_list.json` below are inside the project's folder. Without any
project (no `project` in `config.toml`), the commands use `input/`, `work/` and
`output/` in the current folder as before.

## Command line

```bash
directorai check
```

```bash
directorai plan
```

```bash
directorai render
```

```bash
directorai assemble
```

`directorai run` does all three in one go.

### Look and characters

The defaults aim for a richly rendered 2D animated cartoon, not 3D/CGI:
`style_prompt` is added to every video prompt and `negative_prompt` rules out
3D, photoreal and off-model drift. Change both in `config.toml`.

Three things keep characters accurate, in order of effect:

1. **The start frame.** Every clip is animated from the comic panel itself, so
   characters begin each shot exactly as drawn.
2. **The character sheet.** List each character under `[characters]` in
   `config.toml` with their fixed visual traits. `plan` tags who is in each
   shot (`"characters": ["Mara"]`, editable), and the description is repeated
   in that shot's prompt so they stay on-model as they move.
3. **LoRAs in your graphs.** A style LoRA, and a LoRA trained on your
   characters, added to your ComfyUI graphs gives the strongest consistency.
   That lives in the graphs, not in DirectorAI.

### Character voices

To give every character one fixed voice:

1. Add the optional `tts.json` workflow (a voice-cloning text-to-speech graph);
   see [workflows/README.md](workflows/README.md).
2. Give each character a voice clip, 10 to 30 seconds of clean speech with no
   music: in the app under **Setup > Characters and voices**, or in
   `config.toml`:

   ```toml
   [voices]
   Mara = "voices/mara.wav"
   Dex  = "voices/dex.wav"
   ```

`plan` records who speaks each line (`"speaker": "Mara"`, editable on the shot).
With no speaker set, a shot showing exactly one character is spoken by them.
`render` then reads every such line in that character's clip
(`work/04_voice/`), makes the shot long enough for the line, and `assemble`
lays the line over the clip. A line is only re-read when its text, its speaker
or the voice clip changes.

**Lip-synced alternative.** If your `ltx_dialogue.json` graph takes a reference
voice (LTX-2.3 ID LoRA: a Load Audio node titled `VOICE_SAMPLE`), no `tts.json`
is needed: every line whose speaker has a voice clip is rendered by that graph,
spoken in the clip's voice with the mouth in sync.

A speaker without a voice clip is handled as before: LTX invents a voice from
the shot's voice description, which will not match from shot to shot.

Mouths are animated by the video model from the prompt, not from the audio, so
they are not lip-synced to the line.

If the comic's art is not already in the look you want, add the optional
`restyle.json` workflow to redraw each frame before animation; see
[workflows/README.md](workflows/README.md).

### Captions and thoughts

Not every word in a comic is said out loud, so each shot keeps three kinds of
text apart:

| Field | What it is | How it ends up in the movie |
|---|---|---|
| `dialogue_line` (+ `speaker`) | a speech balloon | spoken, with the mouth moving |
| `narration` | a caption / narration box | read by the narrator over the picture |
| `thought` (+ `thinker`) | a thought bubble, internal monologue | heard in that character's voice, mouth closed |

`plan` sorts them by the look of the lettering (tailed balloon, plain box,
cloud bubble) and by script cues such as `CAPTION:`, `NARRATOR`, `(V.O.)` or
`(thinking)`. Check them on the **Shots** step; each shot has a box for each.

- Captions are read in the voice clip of the character named by `narrator`
  (default `"Narrator"`): add a character called Narrator under
  **Setup > Characters and voices** and give it a voice clip, or point
  `narrator` at one of your characters. Thoughts use the thinker's own clip.
  Both need the `tts.json` graph.
- They never go to the lip-sync model. A shot with only a caption or thought is
  animated by Wan with "nobody is speaking" added to its prompt.
- In a shot, the caption is heard first, then the thought, then any spoken
  line. The clip is made long enough where the video model allows; past that
  the last frame is held. A clip that talks by itself (LTX) waits on its first
  frame while the caption is read, so its lip-sync is untouched.
- `voiceover_text` decides whether they are also drawn on the picture:
  `"auto"` (default) only where there is no voice for them, so nothing is
  silently lost if the TTS graph or a voice clip is missing; `"always"` text as
  well as voice; `"never"` voice only (unvoiced ones are then left out).
- `assemble` also writes `output/rough_cut.srt` with every spoken line,
  caption and thought, timed to the movie.

### plan

Writes `work/shot_list.json`, one entry per panel:

```json
{
  "shot_id": "shot_0012",
  "page": 3, "panel": 4, "panels_on_page": 5,
  "panel_path": "work/02_panels/p0003_panel04.png",
  "workflow_type": "ltx_dialogue",
  "motion_prompt": "She turns from the window, slow push-in on her face",
  "dialogue_line": "You came back.",
  "speaker_voice": "soft low female voice",
  "narration": "",
  "thought": "",
  "thinker": "",
  "characters": ["Mara"],
  "duration_s": 4.0,
  "bridge_with_next": false
}
```

- Look at `work/02_panels/_debug/` first: each page with numbered panel boxes.
  If the order is wrong for manga, set `reading_order = "rtl"`. If small
  panels are missed, lower `min_panel_area`.
- Edit the JSON freely: fix prompts, delete shots, reorder them, change
  durations. Re-running `plan` keeps your entries and only directs new panels
  and those marked `needs_review` (`--force` starts over).
- `plan --no-vlm` skips the vision model and writes placeholder prompts for
  you to fill in.

### render

For every shot without a clip:

0. **Clean** (only if `workflows/clean.json` exists): speech bubbles, captions
   and sound effects are removed from the panel by an image-edit model.
1. **Frame**: the panel becomes a 16:9 still, by outpainting in ComfyUI
   (`reframe = "outpaint"`) or locally over a blurred copy of itself
   (`reframe = "blur"`, no GPU). If `workflows/restyle.json` exists, the frame
   is then redrawn in the animation style.
2. **Clip**:
   - `bridge_with_next: true` → Wan FLF2V from this shot's frame to the next shot's frame
   - `workflow_type: "ltx_dialogue"` with a `dialogue_line` → LTX, with the line and voice in the prompt
     (not when the speaker has a voice clip; see [Character voices](#character-voices))
   - otherwise → Wan I2V

   Missing optional graphs fall back to Wan I2V.
3. **Upscale** (only if `workflows/upscale.json` exists): every finished clip
   is enlarged by a video upscaling graph into `work/04_upscaled/`, and that
   version goes into the movie. This lets the video graph run at a small, fast
   size (for example 832x480) while the movie is 1280x720 or 1920x1080.

Rendering is resumable: stop any time and re-run. A failed shot is reported and
skipped, and retried on the next run. To redo shots you do not like:

```bash
directorai render --shots shot_0012 shot_0040 --redo
```

### assemble

Conforms every clip to the configured size and frame rate, lays each
character's spoken line over its clip, gives silent clips a
silent audio track so the concat never breaks, joins them into
`output/rough_cut.mp4`, and writes `output/rough_cut.edl` (CMX3600; the clips it
references are in `work/05_normalized/`) for fine cutting in DaVinci Resolve.

## Limits worth knowing

- Panel detection is gutter-based. Borderless layouts, overlapping panels and
  full-bleed art come through as one large panel; crop those pages by hand and
  drop the crops into `input/` instead.
- Lettered pages work as input, and the vision model reads the bubbles for
  dialogue. Bubbles are only removed if you add the optional `clean.json`
  workflow; without it they stay in the frames and the video models will
  animate them badly.
- Voices that LTX invents are not consistent from shot to shot. Give the
  characters voice clips (see [Character voices](#character-voices)) to fix
  that; the lines are then consistent but not lip-synced.
- A feature-length runtime is hundreds to thousands of shots at minutes each.
  Render a few pages first.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The end-to-end test runs the whole pipeline against fake ComfyUI and Ollama
servers, so it needs FFmpeg but no GPU.
