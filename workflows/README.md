# Workflows

DirectorAI does not ship ComfyUI graphs: the right graph depends on your GPU,
your model files and your LoRAs. Bring graphs that already work for you in the
ComfyUI UI, mark a few nodes by title, and export them here.

## How to prepare one

Newer templates pack the whole graph into one box (a subgraph), so the nodes
named below are not visible. Double-click the box to open it and set the titles
on the nodes inside; a title on the box itself is not exported.

1. Open a working graph in ComfyUI (the built-in templates under
   **Workflow > Browse Templates > Video** are a good start for Wan 2.2 I2V,
   Wan 2.2 FLF2V and LTX image-to-video).
2. Run it once by hand to confirm it works on your machine.
3. Rename the nodes listed below (right-click the node > **Title**).
   Titles must match exactly.
4. **Workflow > Export (API)** and save with the file name shown.
5. Run `directorai check`.

| File | Required titles | Optional titles |
|---|---|---|
| `wan_i2v.json` | `INPUT_IMAGE`, `POSITIVE_PROMPT`, `OUTPUT_VIDEO` | `NEGATIVE_PROMPT`, `FRAME_COUNT`, `DURATION` |
| `clean.json` (optional) | `INPUT_PANEL`, `OUTPUT_IMAGE` | `POSITIVE_PROMPT`, `NEGATIVE_PROMPT` |
| `outpaint.json` (only if `reframe = "outpaint"`) | `INPUT_PANEL`, `OUTPUT_IMAGE` | `OUTPAINT_PAD`, `POSITIVE_PROMPT`, `NEGATIVE_PROMPT` |
| `restyle.json` (optional) | `INPUT_IMAGE`, `OUTPUT_IMAGE` | `POSITIVE_PROMPT`, `NEGATIVE_PROMPT` |
| `wan_flf2v.json` (optional) | `FIRST_FRAME`, `LAST_FRAME`, `POSITIVE_PROMPT`, `OUTPUT_VIDEO` | `NEGATIVE_PROMPT`, `FRAME_COUNT`, `DURATION` |
| `ltx_dialogue.json` (optional) | `INPUT_IMAGE`, `POSITIVE_PROMPT`, `OUTPUT_VIDEO` | `NEGATIVE_PROMPT`, `FRAME_COUNT`, `DURATION`, `VOICE_SAMPLE` |
| `upscale.json` (optional) | `INPUT_VIDEO`, `OUTPUT_VIDEO` | |
| `tts.json` (optional) | `TTS_TEXT`, `VOICE_SAMPLE`, `OUTPUT_AUDIO` | |
| `smooth.json` (optional) | `INPUT_VIDEO`, `OUTPUT_VIDEO` | |
| `reveal.json` (optional) | `INPUT_IMAGE`, `CHARACTER_REF`, `OUTPUT_IMAGE` | `POSITIVE_PROMPT`, `NEGATIVE_PROMPT`, `CHARACTER_REF_2` |

## Removing speech bubbles: `clean.json`

Pages with lettering are fine as input, and the bubbles help: the vision model
reads them during `plan` to pick up dialogue. But video models turn leftover
lettering into flickering garbage, so it should be gone before animation.

If `clean.json` exists, `render` sends every panel through it before
reframing. Use an instruction-based image-edit graph (the Qwen-Image-Edit or
Flux Kontext templates under **Workflow > Browse Templates > Image**): title
its Load Image node `INPUT_PANEL`, its Save Image node `OUTPUT_IMAGE`, and the
node holding the edit instruction `POSITIVE_PROMPT`. The instruction comes from
`clean_prompt` in `config.toml`. Cleaned panels are kept in `work/02_clean/`;
check a few before rendering video.

## Generate small, then upscale: `upscale.json`

Video models are much faster, and often steadier, at a small size. With
`upscale.json` present, set your video graphs to a small 16:9 size (832x480)
and every finished clip is enlarged before it goes into the movie.

Use any video upscaling graph: a **Load Video** node titled `INPUT_VIDEO`, an
upscale model applied to the frames (or a video upscaler such as SeedVR2), and
a **Save Video** node titled `OUTPUT_VIDEO`. Aim its output at the movie size
set in `config.toml` (`width` / `height`); `assemble` conforms the last few
pixels. Sound is kept: if the graph drops it, it is taken from the original
clip.

## One voice per character: `tts.json`

Use a text-to-speech graph that clones a voice from a short reference clip
(look under **Workflow > Browse Templates > Audio**, or use a TTS custom node
you already have). It must take the reference as a **Load Audio** node; a graph
that only offers built-in named voices will not work.

- `VOICE_SAMPLE`: the Load Audio node holding the reference voice. DirectorAI
  puts the speaking character's clip here.
- `TTS_TEXT`: the node the line to speak is typed into.
- `OUTPUT_AUDIO`: the Save Audio node.

The same graph also reads captions (in the narrator's voice clip) and thought
bubbles (in the thinking character's clip); no extra graph is needed for those.

Run it once by hand with one of your voice clips and listen to the result
before rendering. Seeds in this graph are left as you saved them, so a
character's delivery stays steadier from line to line.

## Changing the art style: `restyle.json`

The video models animate whatever the start frame looks like, so the frame
decides the look far more than the prompt does. If the comic is already drawn
the way you want the movie to look, skip this file.

If it is not (flat colours, black and white, sketchy inks), add `restyle.json`:
an image-edit graph like the one for `clean.json`, with the Load Image node
titled `INPUT_IMAGE`. Every finished 16:9 frame is redrawn with
`restyle_prompt` plus the character-sheet entries for that shot.

Each frame is restyled on its own, so this is where characters can drift.
Compare `work/03_frames/` against the comic before rendering video, and tighten
`restyle_prompt` and the `[characters]` descriptions until they hold. Adding a
style LoRA (and, for the best accuracy, a LoRA trained on your characters) to
this graph and to the video graphs is what makes the look truly consistent.

## What each title goes on

- `INPUT_IMAGE`, `INPUT_PANEL`, `FIRST_FRAME`, `LAST_FRAME`: a **Load Image** node.
- `POSITIVE_PROMPT`, `NEGATIVE_PROMPT`: the text node holding the prompt
  (CLIP Text Encode, or whatever prompt node the template uses). The text must
  be typed into that node, not wired in from another node.
- `OUTPUT_VIDEO`: the node that saves the video (Save Video, or Video Combine
  from VideoHelperSuite). Save as mp4.
- `OUTPUT_IMAGE`: the Save Image node.
- `VOICE_SAMPLE`: a **Load Audio** node. `OUTPUT_AUDIO`: the Save Audio node.
- `FRAME_COUNT`: the node with the `length` / `num_frames` input (for Wan,
  the WanImageToVideo node). With it, each shot gets its own duration from the
  shot list; without it, every clip has the length saved in the graph.
- `DURATION`: for graphs that take the clip length in seconds instead of frames
  (a number node with a `value`). Use it in place of `FRAME_COUNT`.
- `VOICE_SAMPLE` in `ltx_dialogue.json`: the Load Audio node of an LTX-2.3 ID
  LoRA graph. Each speaking character's voice clip is put here, and the prompt
  is sent in that graph's `[VISUAL]` / `[SPEECH]` / `[SOUNDS]` form.
- `OUTPAINT_PAD`: a **Pad Image for Outpainting** node. DirectorAI scales each
  panel to fit the movie frame and writes the left/top/right/bottom padding
  into this node, so panels of any shape end up at exactly 16:9. Without it,
  the graph must do its own padding.

- `CHARACTER_REF` in `reveal.json`: a second **Load Image** node of an
  image-edit graph that takes more than one picture (Qwen Image Edit: wire it
  to `image2` of the text-encode node, and `CHARACTER_REF_2` to `image3`).
  `INPUT_IMAGE` gets the shot's 16:9 frame and `CHARACTER_REF` the reference
  picture of a character who comes into view without being in the panel. The
  picture it saves becomes the shot's last frame, and `wan_flf2v.json` moves
  the camera from the panel to it, so this graph is only used together with
  that one.

- `smooth.json`: a frame-interpolation graph. **Load Video** (`INPUT_VIDEO`) >
  Get Video Components > **Run Frame Interpolation Model** (multiplier 2, with
  a **Load Frame Interpolation Model** node; put a RIFE or FILM model file in
  ComfyUI's `models/frame_interpolation` folder) > Create Video with the fps
  doubled and the original audio > **Save Video** (`OUTPUT_VIDEO`). It runs on
  each clip that was generated at a lower frame rate than the movie, before
  upscaling. Clips already at the movie's rate are not sent to it.
- Outpainting with `frame_adherence = "strict"` (the default): if the graph
  has no `OUTPAINT_PAD` node it is sent the frame at its final shape, with
  plain grey bars where picture is missing, and a prompt telling it to paint
  over the grey only. The app then checks that the panel is still where it
  was, puts the panel's own pixels back, and falls back to blurred edges for
  that shot if the graph redrew the panel twice. Title the prompt node
  `POSITIVE_PROMPT`; if no node has that title, the prompt goes into the one
  text-encode node that has a prompt typed into it.

Seeds are randomised on every job. The video graph should be set to the same
aspect ratio as the movie (for example 832x480 or 1280x720 for a 16:9 movie);
the final size and frame rate are conformed during `assemble`.
