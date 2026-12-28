import json
import zipfile

import cv2
import numpy as np
import pytest

from directorai import comfy, vlm
from directorai.config import load_config
from directorai.ingest import extract_pages, natural_key, read_script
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
    import fitz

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
