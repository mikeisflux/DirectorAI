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
2. Put the script next to them as `.txt` or `.md`. If it has `PAGE 1`,
   `PAGE 2` ... headings, each panel is matched against its own page's text;
   otherwise the script is aligned by position through the comic.
3. Export your ComfyUI graphs into `workflows/`; see
   [workflows/README.md](workflows/README.md).
4. Run `directorai check`.

## Usage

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

1. **Frame**: the panel becomes a 16:9 still, by outpainting in ComfyUI
   (`reframe = "outpaint"`) or locally over a blurred copy of itself
   (`reframe = "blur"`, no GPU).
2. **Clip**:
   - `bridge_with_next: true` → Wan FLF2V from this shot's frame to the next shot's frame
   - `workflow_type: "ltx_dialogue"` with a `dialogue_line` → LTX, with the line and voice in the prompt
   - otherwise → Wan I2V

   Missing optional graphs fall back to Wan I2V.

Rendering is resumable: stop any time and re-run. A failed shot is reported and
skipped, and retried on the next run. To redo shots you do not like:

```bash
directorai render --shots shot_0012 shot_0040 --redo
```

### assemble

Conforms every clip to the configured size and frame rate, gives silent clips a
silent audio track so the concat never breaks, joins them into
`output/rough_cut.mp4`, and writes `output/rough_cut.edl` (CMX3600; the clips it
references are in `work/05_normalized/`) for fine cutting in DaVinci Resolve.

## Limits worth knowing

- Panel detection is gutter-based. Borderless layouts, overlapping panels and
  full-bleed art come through as one large panel; crop those pages by hand and
  drop the crops into `input/` instead.
- Speech bubbles are not removed from the panels. The negative prompt
  discourages text, but for clean results use a textless version of the pages
  if you have one.
- Character voices from LTX are not consistent from shot to shot. For a real
  cut, expect to replace dialogue audio (TTS or recorded) in the editor.
- A feature-length runtime is hundreds to thousands of shots at minutes each.
  Render a few pages first.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

The end-to-end test runs the whole pipeline against fake ComfyUI and Ollama
servers, so it needs FFmpeg but no GPU.
