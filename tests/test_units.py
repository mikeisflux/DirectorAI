import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pytest

from directorai import comfy, vlm
from directorai.config import load_config
from directorai.ingest import (extract_pages, load_page_meta, looks_like_spread, natural_key,
                               parse_page_list, parse_spread_list, read_script)
from directorai.panels import detect_panels, sort_reading_order
from directorai.script import ScriptIndex


def make_page(dark=False):
    """3 panels: two side by side on top, one wide below. Top-left has a white interior."""
    bg, ink = (0, 255) if dark else (255, 0)
    img = np.full((1500, 1000, 3), bg, np.uint8)
    cv2.rectangle(img, (50, 50), (480, 700), (ink,) * 3, 6)            # outlined, empty inside
    cv2.rectangle(img, (520, 50), (950, 700), (120, 90, 60), -1)
    cv2.rectangle(img, (50, 760), (950, 1450), (60, 120, 200), -1)
    cv2.circle(img, (300, 300), 40, (ink,) * 3, -1)                    # art inside panel 1
    cv2.line(img, (480, 400), (520, 400), (ink,) * 3, 3)               # thin bridge across the gutter
    return img


@pytest.mark.parametrize("dark", [False, True])
def test_panel_detection_and_order(dark):
    boxes = sort_reading_order(detect_panels(make_page(dark)))
    assert len(boxes) == 3
    (x1, y1, w1, h1), (x2, y2, _, _), (x3, y3, w3, _) = boxes
    assert x1 < 100 and y1 < 100 and abs(w1 - 430) < 25 and abs(h1 - 650) < 25
    assert x2 > 480 and y2 < 100
    assert y3 > 700 and w3 > 850


def test_rtl_order_and_splash():
    boxes = sort_reading_order(detect_panels(make_page()), rtl=True)
    assert boxes[0][0] > 480 and boxes[1][0] < 100 and boxes[2][1] > 700
    splash = np.random.default_rng(0).integers(0, 255, (900, 600, 3), dtype=np.uint8)
    assert detect_panels(splash) == [(0, 0, 600, 900)]


def test_ingest_mixed_sources(tmp_path):
    src = tmp_path / "input"
    src.mkdir()
    ok, png = cv2.imencode(".png", make_page())
    for name in ("page10.png", "page2.png"):
        (src / name).write_bytes(png.tobytes())
    with zipfile.ZipFile(src / "zz_issue.cbz", "w") as zf:
        zf.writestr("b/002.png", png.tobytes())
        zf.writestr("b/001.png", png.tobytes())
        zf.writestr("__MACOSX/junk.png", b"x")
    (src / "script.md").write_text("PAGE 1\nhello", encoding="utf-8")
    pages = extract_pages(src, tmp_path / "pages")
    assert [p.name for p in pages] == [f"page_{i:04d}.png" for i in range(1, 5)]
    # 2-page archive is too short to trim; loose images are never trimmed
    assert len(extract_pages(src, tmp_path / "pages", 2, 2)) == 4
    assert read_script(src) == "PAGE 1\nhello"
    assert sorted(["p10", "p2", "p1"], key=natural_key) == ["p1", "p2", "p10"]


def test_script_excerpts():
    s = ScriptIndex("Intro\n\n## PAGE 1\nA: hi\n\nPAGE 2\nB: bye\n\n**Page 3**\nC: end")
    assert s.has_page_headings
    assert "A: hi" in s.excerpt(1, 0) and "B: bye" not in s.excerpt(1, 0)
    assert "C: end" in s.excerpt(3, 0) and s.excerpt(9, 0) == ""
    flat = ScriptIndex("\n".join(f"line {i:04d}" for i in range(2000)))
    assert not flat.has_page_headings
    assert flat.excerpt(1, 0.0, 500).startswith("line 0000")
    mid = flat.excerpt(1, 0.5, 500)
    assert "line 1000" in mid and mid.startswith("line ")
    assert "line 1999" in flat.excerpt(1, 1.0, 500)


def test_normalize_shot():
    n = vlm.normalize_shot({"workflow_type": "ltx_dialogue", "motion_prompt": "x", "dialogue_line": "",
                            "duration_s": "99", "bridge_with_next": "true"}, 5)
    assert n["workflow_type"] == "wan_i2v" and n["duration_s"] == 10.0 and n["bridge_with_next"] is False
    n = vlm.normalize_shot({"workflow_type": "nope", "dialogue_line": "Hi"}, 5)
    assert n["workflow_type"] == "ltx_dialogue" and n["needs_review"] and n["duration_s"] == 5.0


WF = {
    "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}, "_meta": {"title": "INPUT_IMAGE"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "old", "clip": ["9", 0]}, "_meta": {"title": "POSITIVE_PROMPT"}},
    "3": {"class_type": "KSampler", "inputs": {"seed": 5, "steps": 20}, "_meta": {"title": "KSampler"}},
    "4": {"class_type": "WanImageToVideo", "inputs": {"length": 81}, "_meta": {"title": "FRAME_COUNT"}},
    "5": {"class_type": "SaveVideo", "inputs": {}, "_meta": {"title": "OUTPUT_VIDEO"}},
}


def test_workflow_editing(tmp_path):
    wf = json.loads(json.dumps(WF))
    comfy.set_image(wf, "INPUT_IMAGE", "new.png")
    comfy.set_text(wf, "POSITIVE_PROMPT", "new prompt")
    assert comfy.set_text(wf, "NEGATIVE_PROMPT", "x", required=False) is False
    assert comfy.set_frame_count(wf, 49)
    comfy.randomize_seeds(wf)
    assert wf["1"]["inputs"]["image"] == "new.png" and wf["2"]["inputs"]["text"] == "new prompt"
    assert wf["2"]["inputs"]["clip"] == ["9", 0] and wf["4"]["inputs"]["length"] == 49
    assert wf["3"]["inputs"]["steps"] == 20
    with pytest.raises(comfy.ComfyError):
        comfy.find_node(wf, "LAST_FRAME")
    ui = tmp_path / "ui.json"
    ui.write_text(json.dumps({"nodes": [], "links": []}))
    with pytest.raises(comfy.ComfyError, match="API"):
        comfy.load_workflow(ui)


def test_frames_and_outputs():
    assert comfy.snap_frames(5, 16, 4) == 81 and comfy.snap_frames(5, 24, 8) == 121
    outs = {"5": {"images": [{"filename": "a.webp", "subfolder": "", "type": "output"},
                             {"filename": "a.mp4", "subfolder": "", "type": "output"}]},
            "7": {"images": [{"filename": "p.png", "subfolder": "", "type": "temp"}]}}
    assert comfy.pick_output(outs, "5", True)["filename"] == "a.mp4"
    assert comfy.pick_output(outs, None, False)["filename"] == "p.png"
    with pytest.raises(comfy.ComfyError):
        comfy.pick_output({"5": {}}, "5", True)


def test_config(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('reframe = "blur"\nwork_dir = "w"\n[workflows]\nltx = "x.json"\n')
    cfg = load_config(p)
    assert cfg.reframe == "blur" and cfg.shot_list_path.as_posix() == "w/shot_list.json"
    assert cfg.workflows["ltx"] == "x.json" and cfg.workflows["wan_i2v"] == "wan_i2v.json"
    p.write_text("bogus = 1\n")
    with pytest.raises(ValueError):
        load_config(p)


def test_pdf_cover_skipping(tmp_path, capsys):
    import pymupdf as fitz

    src = tmp_path / "input"
    src.mkdir()
    doc = fitz.open()
    for i in range(8):
        doc.new_page(width=200, height=300).insert_text((20, 150), f"P{i + 1}", fontsize=40)
    doc.save(src / "book.pdf")
    assert len(extract_pages(src, tmp_path / "pages")) == 8
    pages = extract_pages(src, tmp_path / "pages", skip_front=2, skip_back=2)
    assert len(pages) == 4 and "using pages 3-6" in capsys.readouterr().out
    # first kept page is PDF page 3: render page 3 directly and compare
    want = fitz.open(src / "book.pdf")[2].get_pixmap(dpi=200)
    got = cv2.imread(str(pages[0]))
    assert got.shape[:2] == (want.height, want.width)
    ref = np.frombuffer(want.samples, np.uint8).reshape(want.height, want.width, want.n)[:, :, :3]
    assert np.array_equal(got[:, :, ::-1], ref)
    assert len(extract_pages(src, tmp_path / "pages", skip_front=1, skip_back=0)) == 7


def art(seed, w=800, h=1200):
    """Smooth full-bleed 'artwork' with no margins."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (h // 60, w // 60, 3), dtype=np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def test_page_list_parsing():
    assert parse_page_list([3, "12-14", "7"]) == {3, 7, 12, 13, 14}
    assert parse_spread_list([8, "20-21"]) == {8, 20}
    for bad in (["x"], [0], ["5-3"], [True]):
        with pytest.raises(ValueError):
            parse_page_list(bad)
    with pytest.raises(ValueError):
        parse_spread_list(["8-12"])


def test_spread_detection():
    spread = art(1, w=1600)
    left, right = spread[:, :800], spread[:, 800:]
    assert looks_like_spread(left, right)
    assert not looks_like_spread(right, left)            # wrong order: edges do not meet
    assert not looks_like_spread(art(2), art(3))         # two unrelated full-bleed pages
    assert not looks_like_spread(make_page(), make_page())  # white margins at the fold
    assert not looks_like_spread(spread, spread)         # already double-width


def test_skip_ads_and_join_spreads(tmp_path, capsys):
    """10-page book: covers 1,2,9,10; ad on 5; pages 6-7 are a spread with panels across the fold."""
    spread = np.full((1200, 1600, 3), 255, np.uint8)
    cv2.rectangle(spread, (60, 60), (1540, 560), (90, 60, 160), -1)      # one panel across both pages
    cv2.rectangle(spread, (60, 640), (700, 1140), (60, 140, 90), -1)     # left page only
    cv2.rectangle(spread, (760, 640), (1540, 1140), (160, 120, 40), -1)  # crosses the fold too
    imgs = {i: art(i) for i in (1, 2, 5, 9, 10)}
    imgs.update({3: make_page(), 4: make_page(), 6: spread[:, :800], 7: spread[:, 800:], 8: make_page()})
    src = tmp_path / "input"
    src.mkdir()
    with zipfile.ZipFile(src / "book.cbz", "w") as zf:
        for i, img in imgs.items():
            zf.writestr(f"{i:03d}.png", cv2.imencode(".png", img)[1].tobytes())

    pages_dir = tmp_path / "pages"
    pages = extract_pages(src, pages_dir, 2, 2, skip_pages=[5], detect_spreads=True)
    meta = load_page_meta(pages_dir)
    assert [m["source"] for m in meta] == ["book.cbz p3", "book.cbz p4", "book.cbz p6-7", "book.cbz p8"]
    assert [m["script_pages"] for m in meta] == [[1], [2], [3, 4], [5]]
    assert [m["spread"] for m in meta] == [False, False, True, False]
    out = capsys.readouterr().out
    assert "skipping page(s) 5" in out and "p6-7 joined (auto-detected)" in out
    joined = cv2.imread(str(pages[2]))
    assert joined.shape[:2] == (1200, 1600)

    boxes = sort_reading_order(detect_panels(joined, 0.035 / 2))
    assert len(boxes) == 3
    assert boxes[0][2] > 1400                                   # top panel spans both pages
    assert boxes[1][0] < 100 and boxes[2][0] + boxes[2][2] > 1500 and boxes[2][0] < 800

    # same result with detection off and the spread listed by hand; bad entries are reported
    extract_pages(src, pages_dir, 2, 2, skip_pages=[5, 40], spread_pages=["6-7", 4], detect_spreads=False)
    assert [m["source"] for m in load_page_meta(pages_dir)] == [m["source"] for m in meta]
    out = capsys.readouterr().out
    assert "listed in spread_pages" in out and "spread_pages [4] not joined" in out and "[40] are beyond" in out
    # nothing listed, detection off: pages stay separate
    assert len(extract_pages(src, pages_dir, 2, 2, skip_pages=[5])) == 5


def test_double_width_pdf_page(tmp_path):
    import pymupdf

    src = tmp_path / "input"
    src.mkdir()
    doc = pymupdf.open()
    for w in (200, 400, 200):
        doc.new_page(width=w, height=300)
    doc.save(src / "b.pdf")
    extract_pages(src, tmp_path / "pages", detect_spreads=True)
    meta = load_page_meta(tmp_path / "pages")
    assert [m["spread"] for m in meta] == [False, True, False]
    assert [m["script_pages"] for m in meta] == [[1], [2, 3], [4]]


def test_word_script(tmp_path):
    import zipfile

    from directorai.ingest import read_script
    from directorai.script import ScriptIndex

    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    par = lambda *runs: "<w:p>" + "".join(f"<w:r><w:t>{r}</w:t></w:r>" for r in runs) + "</w:p>"
    body = (par("PAGE ", "1") + par("MARA: You came", " back.") + "<w:p><w:r><w:t>Panel 2</w:t><w:tab/><w:t>Rain</w:t><w:br/><w:t>falls</w:t></w:r></w:p>"
            + "<w:tbl><w:tr><w:tc>" + par("PAGE 2") + "</w:tc><w:tc>" + par("DEX: I did &amp; I stay.") + "</w:tc></w:tr></w:tbl>"
            + "<w:sectPr/>")
    with zipfile.ZipFile(tmp_path / "script.docx", "w") as zf:
        zf.writestr("word/document.xml", f"<w:document {w}><w:body>{body}</w:body></w:document>")
    (tmp_path / "~$script.docx").write_bytes(b"lock file, not a zip")
    (tmp_path / "z_notes.txt").write_text("PAGE 3\nThe end.")
    text = read_script(tmp_path)
    assert text.startswith("PAGE 1\nMARA: You came back.\nPanel 2\tRain\nfalls\nPAGE 2\tDEX: I did & I stay.")
    pages = ScriptIndex(text).pages
    assert sorted(pages) == [1, 2, 3] and "MARA" in pages[1] and "DEX" in pages[2]

    (tmp_path / "broken.docx").write_bytes(b"not a zip")
    try:
        read_script(tmp_path)
        raise AssertionError("expected a clear error")
    except RuntimeError as e:
        assert "broken.docx" in str(e)


def test_bracketed_pages_and_numbered_panels():
    from directorai.script import ScriptIndex

    idx = ScriptIndex("Title\n\n[PAGE 1]\nLAYOUT: Two panels.\nPanel 1 (Top):\nA garage.\nJosh: \"Hi.\"\n"
                      "Panel 2 (Bottom):\nMary Jo: \"Cold.\"\n\n[PAGE 2]\nPanel 1:\nNight.\nPanel 3:\nOdd numbering.\n")
    assert sorted(idx.pages) == [1, 2] and idx.has_page_headings
    one = idx.excerpt(1, 0, panel=1, panels_on_page=2)
    assert "LAYOUT: Two panels." in one and "Josh" in one and "Mary Jo" not in one
    two = idx.excerpt(1, 0, panel=2, panels_on_page=2)
    assert "LAYOUT" in two and "Mary Jo" in two and "Josh" not in two
    assert "Josh" in idx.excerpt(1, 0, panel=1, panels_on_page=3) and "Mary Jo" in idx.excerpt(1, 0, panel=1, panels_on_page=3)
    assert "Odd numbering" in idx.excerpt(2, 0, panel=1, panels_on_page=2)     # 1, 3 is not 1..2: whole page
    assert "Josh" in idx.excerpt(1, 0) and "Mary Jo" in idx.excerpt(1, 0)


def test_vision_panel_detection_splits_merged_rows(monkeypatch):
    from directorai import panels

    page = np.zeros((1148, 728, 3), dtype=np.uint8)
    answers = [
        # whole page: a top panel, and a bottom row the model returned as one box
        [{"bbox_2d": [50, 40, 680, 500]}, {"bbox_2d": [50, 540, 680, 1100]}],
        [{"bbox_2d": [0, 0, 728, 1148]}],                                     # top box looked at again: one panel
        # bottom box: really two panels (answers are in the grid the crop was resized to, 980x868)
        [{"bbox_2d": [0, 0, 470, 868]}, {"bbox_2d": [510, 0, 980, 868]}],
    ]

    class Reply:
        def __init__(self, boxes): self.boxes = boxes
        def raise_for_status(self): pass
        def json(self): return {"message": {"content": "```json\n" + json.dumps(self.boxes) + "\n```"}}

    monkeypatch.setattr(panels.requests, "post", lambda *a, **k: Reply(answers.pop(0)))
    boxes = sort_reading_order(panels.detect_panels_vlm(page, "http://x", "m"))
    assert len(boxes) == 3 and not answers
    assert boxes[0] == (50, 40, 630, 460)
    assert boxes[1][0] == 50 and boxes[2][0] > 300 and boxes[1][1] == boxes[2][1] == 540

    def down(*a, **k): raise panels.requests.ConnectionError()
    monkeypatch.setattr(panels.requests, "post", down)
    assert panels.detect_panels_vlm(page, "http://x", "m") is None


def test_hand_drawn_boxes_and_renumbered_shots_keep_their_files(tmp_path):
    from directorai.config import Config
    from directorai.panels import slice_page
    from directorai.plan import _carry_files

    page = tmp_path / "page.png"
    cv2.imwrite(str(page), np.random.default_rng(1).integers(0, 255, (900, 600, 3), dtype=np.uint8))
    recs = slice_page(page, 1, tmp_path / "panels", boxes=[(300, 0, 300, 900), (0, 0, 300, 900)])
    assert [r["box"] for r in recs] == [[0, 0, 300, 900], [300, 0, 300, 900]]       # as drawn, in reading order
    first = Path(recs[0]["panel_path"])
    stamp = first.stat().st_mtime_ns
    slice_page(page, 1, tmp_path / "panels", boxes=[(0, 0, 300, 900), (300, 0, 300, 450), (300, 450, 300, 450)])
    assert first.stat().st_mtime_ns == stamp                                         # unchanged picture: file left alone

    cfg = Config(work_dir=tmp_path / "work")
    for d in (cfg.clean_dir, cfg.frames_dir):
        d.mkdir(parents=True)
    for sid in ("shot_0001", "shot_0002", "shot_0003"):
        (cfg.clean_dir / f"{sid}.png").write_text(sid)
        (cfg.frames_dir / f"{sid}.png").write_text(sid)
    # shot 2 was split in two, so old shot 3 is now shot 4
    _carry_files(cfg, {"shot_0001": "shot_0001", "shot_0003": "shot_0004"},
                 {"shot_0001", "shot_0002", "shot_0003", "shot_0004"})
    assert sorted(p.name for p in cfg.clean_dir.iterdir()) == ["shot_0001.png", "shot_0004.png"]
    assert (cfg.frames_dir / "shot_0004.png").read_text() == "shot_0003"


def test_voiceover_timing(tmp_path):
    from directorai import voice
    from directorai.config import Config

    cfg = Config(work_dir=tmp_path)
    shot = {"shot_id": "s1", "narration": "One two three.", "thought": "Hm."}
    # no voices: both are on-screen text at a reading pace, one after the other
    plan = voice.plan_audio(cfg, shot, 1.0, False, None)
    assert [(g["kind"], g["start"], g["end"], g["show"]) for g in plan["segments"]] == [
        ("narration", 0.0, 2.0, True), ("thought", 2.25, 4.25, True)]
    assert (plan["lead"], plan["main_start"], plan["length"]) == (0.0, None, 4.55)
    # a clip that talks by itself waits for them on its first frame
    plan = voice.plan_audio(cfg, shot, 3.0, True, None)
    assert (plan["lead"], plan["main_start"], plan["length"]) == (4.5, 4.5, 7.5)
    # voice only, and there is no voice: the text is left out and the shot is untouched
    cfg.voiceover_text = "never"
    assert voice.plan_audio(cfg, shot, 1.0, False, None) == {"segments": [], "lead": 0.0, "main_start": None, "length": 1.0}
    assert voice.plan_audio(cfg, {"shot_id": "old"}, 3.0, True, None)["length"] == 3.0   # shot from an older list
    assert voice.reading_seconds("word " * 26) == 10.8

    cfg.voices = {"Mara": "m.wav", "The Narrator": "n.wav"}
    cfg.narrator = "the narrator"
    assert voice.narrator_of(cfg) == "The Narrator"
    assert voice.thinker_of(cfg, {"thinker": "MARA"}) == "Mara"
    assert voice.thinker_of(cfg, {"characters": ["mara"]}) == "Mara"          # alone in the shot: it is their thought
    assert voice.thinker_of(cfg, {"characters": ["Mara", "Dex"]}) is None
    assert voice.wanted(cfg, {"narration": "Later."}, "narration")["speaker"] == "The Narrator"
    assert voice.wanted(cfg, {"thought": "Hm."}, "thought") is None


def test_voice_reference_excerpt(tmp_path):
    """A dialogue graph gets a short piece of a long voice clip; a short clip is sent as it is."""
    import shutil
    import subprocess

    import pytest

    from directorai import voice
    from directorai.config import Config

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    long, short = tmp_path / "long.mp3", tmp_path / "short.wav"
    # two seconds of silence, then a tone: the excerpt starts at the first sound
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=2", "-f", "lavfi",
                    "-i", "sine=frequency=300:duration=14", "-filter_complex", "[0][1]concat=n=2:v=0:a=1", str(long)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=4", str(short)], check=True)
    cfg = Config(work_dir=tmp_path / "work")
    cut = voice.reference_excerpt(cfg, long, "Mara")
    assert cut == cfg.voice_dir / "_ref_Mara.flac" and abs(voice.seconds(cut) - 5.0) < 0.2
    loud = subprocess.run(["ffmpeg", "-v", "info", "-t", "1", "-i", str(cut), "-af", "volumedetect", "-f", "null", "-"],
                          capture_output=True, text=True).stderr
    assert "mean_volume: -9" not in loud and "mean_volume: -inf" not in loud
    made = cut.stat().st_mtime_ns
    assert voice.reference_excerpt(cfg, long, "Mara") == cut and cut.stat().st_mtime_ns == made  # kept, not cut again
    assert voice.reference_excerpt(cfg, short, "Dex") == short
    cfg.ltx_voice_seconds = 0
    assert voice.reference_excerpt(cfg, long, "Mara") == long
    assert voice.reference_excerpt(cfg, tmp_path / "missing.wav", "X") == tmp_path / "missing.wav"


def test_strict_frame_keeps_the_panel(tmp_path):
    """The panel's own pixels are what ends up in the frame, and a redrawn panel is told apart from a kept one."""
    from directorai import reframe

    panel = tmp_path / "panel.png"
    cv2.imwrite(str(panel), make_page()[:600, :600])
    fitted, canvas = tmp_path / "fit.png", tmp_path / "canvas.png"
    left, top, right, bottom = reframe.fit_inside(panel, fitted, 1280, 720)
    assert (top, bottom) == (0, 0) and left > 200 and right > 200
    reframe.pad_canvas(fitted, canvas, 1280, 720, left, top)
    made = cv2.imread(str(canvas))
    assert made.shape[:2] == (720, 1280) and (made[:, :left] == reframe.GREY).all() and (made[:, -right:] == reframe.GREY).all()

    # a faithful outpaint: same picture in the middle (a little noisier), something new at the sides
    src = cv2.imread(str(fitted))
    good = np.full((720, 1280, 3), 60, np.uint8)
    good[:, left:left + src.shape[1]] = cv2.GaussianBlur(src, (0, 0), 1.2)
    cv2.imwrite(str(tmp_path / "good.png"), good)
    assert reframe.same_picture(tmp_path / "good.png", fitted, left, top) > 0.9
    reframe.lock_panel(tmp_path / "good.png", fitted, left, top, right, bottom)
    locked = cv2.imread(str(tmp_path / "good.png"))
    inner = slice(left + 40, left + src.shape[1] - 40)
    assert (locked[:, inner] == src[:, 40:-40]).all()                       # exactly the panel
    assert (locked[:, :left] == 60).all() and (locked[:, left + src.shape[1]:] == 60).all()   # the new picture is kept

    # a "zoomed out" redraw: the panel shrunk into the middle of a new scene
    bad = np.full((720, 1280, 3), 60, np.uint8)
    small = cv2.resize(src, (src.shape[1] // 2, src.shape[0] // 2))
    bad[180:180 + small.shape[0], 460:460 + small.shape[1]] = small
    cv2.imwrite(str(tmp_path / "bad.png"), bad)
    assert reframe.same_picture(tmp_path / "bad.png", fitted, left, top) < 0.7
