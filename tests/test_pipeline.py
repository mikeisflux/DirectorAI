"""End-to-end run against fake ComfyUI + Ollama servers (needs ffmpeg for the final stage)."""
import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from directorai.cli import main
from test_units import art, make_page

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def api_workflow(kind):
    img_titles = {"outpaint": ["INPUT_PANEL"], "clean": ["INPUT_PANEL"], "flf": ["FIRST_FRAME", "LAST_FRAME"]}.get(kind, ["INPUT_IMAGE"])
    wf = {str(i): {"class_type": "LoadImage", "inputs": {"image": ""}, "_meta": {"title": t}}
          for i, t in enumerate(img_titles, start=1)}
    wf["10"] = {"class_type": "CLIPTextEncode", "inputs": {"text": ""}, "_meta": {"title": "POSITIVE_PROMPT"}}
    wf["11"] = {"class_type": "KSampler", "inputs": {"seed": 1}, "_meta": {"title": "KSampler"}}
    if kind == "clean":
        wf["20"] = {"class_type": "SaveImage", "inputs": {}, "_meta": {"title": "OUTPUT_IMAGE"}}
    elif kind == "outpaint":
        wf["12"] = {"class_type": "ImagePadForOutpaint",
                    "inputs": {"left": 0, "top": 0, "right": 0, "bottom": 0}, "_meta": {"title": "OUTPAINT_PAD"}}
        wf["20"] = {"class_type": "SaveImage", "inputs": {}, "_meta": {"title": "OUTPUT_IMAGE"}}
    else:
        wf["12"] = {"class_type": "X", "inputs": {"length": 81}, "_meta": {"title": "FRAME_COUNT"}}
        wf["20"] = {"class_type": kind, "inputs": {}, "_meta": {"title": "OUTPUT_VIDEO"}}
    return wf


def tts_workflow():
    return {"1": {"class_type": "LoadAudio", "inputs": {"audio": ""}, "_meta": {"title": "VOICE_SAMPLE"}},
            "10": {"class_type": "TTS", "inputs": {"text": "", "seed": 7}, "_meta": {"title": "TTS_TEXT"}},
            "20": {"class_type": "SaveAudio", "inputs": {}, "_meta": {"title": "OUTPUT_AUDIO"}}}


@pytest.fixture
def servers(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    cv2.imwrite(str(media / "frame.png"), make_page()[:540, :960])
    base = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=832x480:rate=16:duration=1"]
    subprocess.run(base + ["-pix_fmt", "yuv420p", str(media / "silent.mp4")], check=True)
    subprocess.run(base + ["-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", str(media / "talk.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=2",
                    str(media / "line.flac")], check=True)
    state = {"prompts": {}, "fail_once": {"shot_0002"}, "ollama_calls": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/system_stats":
                return self._json({})
            if self.path.startswith("/history/"):
                pid = self.path.rsplit("/", 1)[1]
                wf = state["prompts"][pid]
                out = wf["20"]
                first = wf["1"]["inputs"].get("image", "")
                if out["_meta"]["title"] == "OUTPUT_VIDEO" and any(s in first for s in state["fail_once"]):
                    state["fail_once"].clear()
                    return self._json({pid: {"status": {"status_str": "error", "completed": False, "messages": [
                        ["execution_error", {"node_type": "KSampler", "exception_message": "CUDA out of memory"}]]},
                        "outputs": {}}})
                name = {"SaveImage": "frame.png", "ltx": "talk.mp4", "SaveAudio": "line.flac"}.get(out["class_type"], "silent.mp4")
                return self._json({pid: {"status": {"status_str": "success", "completed": True},
                                         "outputs": {"20": {"images": [{"filename": name, "subfolder": "", "type": "output"}]}}}})
            if self.path.startswith("/view"):
                name = self.path.split("filename=")[1].split("&")[0]
                data = (media / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            self._json({}, 404)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/upload/image":
                name = raw.split(b'filename="')[1].split(b'"')[0].decode()
                return self._json({"name": name, "subfolder": "", "type": "input"})
            if self.path == "/prompt":
                pid = f"p{len(state['prompts'])}"
                state["prompts"][pid] = json.loads(raw)["prompt"]
                return self._json({"prompt_id": pid})
            if self.path == "/api/chat":
                req = json.loads(raw)
                n = len(state["ollama_calls"])
                state["ollama_calls"].append(req["messages"][1]["content"])
                shot = [
                    {"workflow_type": "wan_i2v", "motion_prompt": "She walks in", "dialogue_line": "",
                     "characters": ["mara", "Stranger"],
                     "duration_s": 4, "bridge_with_next": True},
                    {"workflow_type": "ltx_dialogue", "motion_prompt": "He turns", "dialogue_line": "Hello there",
                     "speaker_voice": "deep voice", "duration_s": 5, "bridge_with_next": False},
                    {"workflow_type": "wan_i2v", "motion_prompt": "Wide shot", "dialogue_line": "",
                     "duration_s": 3, "bridge_with_next": True},
                ][n % 3]
                if state.get("replies"):
                    shot = state["replies"][n % len(state["replies"])]
                return self._json({"message": {"content": json.dumps(shot)}})
            self._json({}, 404)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{srv.server_address[1]}", state
    srv.shutdown()


def test_full_pipeline(tmp_path, servers, monkeypatch, capsys):
    addr, state = servers
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "input/script.md").write_text("PAGE 1\nHIM: Hello there\n")
    (tmp_path / "workflows").mkdir()
    for name, kind in (("outpaint", "outpaint"), ("wan_i2v", "wan"), ("wan_flf2v", "flf"), ("ltx_dialogue", "ltx")):
        (tmp_path / f"workflows/{name}.json").write_text(json.dumps(api_workflow(kind)))
    (tmp_path / "config.toml").write_text(
        f'comfy_server = "{addr}"\nollama_url = "http://{addr}"\nstyle_prompt = "anime"\nframe_adherence = "loose"\n'
        '[characters]\nMara = "silver bob, red jacket"\n')

    assert main(["plan"]) == 0
    shots = json.loads((tmp_path / "work/shot_list.json").read_text())
    assert [s["workflow_type"] for s in shots] == ["wan_i2v", "ltx_dialogue", "wan_i2v"]
    assert shots[0]["bridge_with_next"] is True and shots[2]["bridge_with_next"] is False  # last never bridges
    assert "HIM: Hello there" in state["ollama_calls"][0]
    assert shots[0]["source"] == "page1.png" and shots[0]["script_pages"] == [1]
    assert "- Mara: silver bob, red jacket" in state["ollama_calls"][0]
    assert shots[0]["characters"] == ["mara", "Stranger"] and shots[1]["characters"] == []
    assert "Hello there" in state["ollama_calls"][2].split("already used")[1]

    # shot 2's first attempt hits a simulated OOM: render reports failure, the rest still renders
    assert main(["render"]) == 1
    assert "CUDA out of memory" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "work/04_clips").iterdir()) == ["shot_0001.mp4", "shot_0003.mp4"]
    assert cv2.imread("work/03_frames/shot_0001.png").shape[:2] == (720, 1280)

    sent = list(state["prompts"].values())
    pad = next(w for w in sent if "12" in w and w["12"]["class_type"] == "ImagePadForOutpaint")["12"]["inputs"]
    assert pad["left"] + pad["right"] > 0 and pad["top"] == pad["bottom"] == 0
    flf = next(w for w in sent if w["20"]["class_type"] == "flf")
    assert "shot_0001" in flf["1"]["inputs"]["image"] and "shot_0002" in flf["2"]["inputs"]["image"]
    assert flf["12"]["inputs"]["length"] == 65 and flf["11"]["inputs"]["seed"] != 1
    assert flf["10"]["inputs"]["text"] == "She walks in. Mara: silver bob, red jacket. anime"

    n_before = len(state["prompts"])
    assert main(["render"]) == 0                      # resume: only the failed shot is retried
    assert len(state["prompts"]) == n_before + 1
    ltx = list(state["prompts"].values())[-1]
    assert ltx["20"]["class_type"] == "ltx" and 'deep voice: "Hello there"' in ltx["10"]["inputs"]["text"]
    assert ltx["12"]["inputs"]["length"] == 121

    assert main(["assemble"]) == 0
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
         "-of", "json", "output/rough_cut.mp4"], capture_output=True, text=True, check=True).stdout)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"], video["r_frame_rate"]) == (1280, 720, "24/1")
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    assert 2.8 < float(info["format"]["duration"]) < 3.3
    edl = (tmp_path / "output/rough_cut.edl").read_text()
    assert edl.count("FROM CLIP NAME") == 3 and "00:00:02:00 00:00:03:00" in edl

    # re-planning keeps the existing (possibly hand-edited) shots without calling the model again
    calls = len(state["ollama_calls"])
    assert main(["plan"]) == 0 and len(state["ollama_calls"]) == calls


def test_blur_reframe_without_vlm(tmp_path, servers, monkeypatch):
    addr, state = servers
    state["fail_once"].clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows/wan_i2v.json").write_text(json.dumps(api_workflow("wan")))
    (tmp_path / "config.toml").write_text(f'comfy_server = "{addr}"\nreframe = "blur"\n')
    assert main(["plan", "--no-vlm"]) == 0
    assert not state["ollama_calls"]
    assert main(["render", "--shots", "shot_0002"]) == 0
    assert [p.name for p in (tmp_path / "work/04_clips").iterdir()] == ["shot_0002.mp4"]
    assert cv2.imread("work/03_frames/shot_0002.png").shape[:2] == (720, 1280)
    assert all(w["20"]["class_type"] == "wan" for w in state["prompts"].values())
    assert main(["render", "--shots", "shot_9999"]) == 1

    # adding clean.json routes panels through text removal before reframing
    (tmp_path / "workflows/clean.json").write_text(json.dumps(api_workflow("clean")))
    state["prompts"].clear()
    assert main(["render", "--shots", "shot_0001"]) == 0
    first, second = list(state["prompts"].values())
    assert first["20"]["class_type"] == "SaveImage" and "shot_0001_raw" in first["1"]["inputs"]["image"]
    assert first["10"]["inputs"]["text"].startswith("Remove all speech bubbles")
    assert second["20"]["class_type"] == "wan"
    assert (tmp_path / "work/02_clean/shot_0001.png").exists()

    # restyle.json redraws the finished frame; default style steers away from 3D
    restyle = api_workflow("clean")
    restyle["1"]["_meta"]["title"] = "INPUT_IMAGE"
    (tmp_path / "workflows/restyle.json").write_text(json.dumps(restyle))
    state["prompts"].clear()
    assert main(["render", "--shots", "shot_0003"]) == 0
    clean, styled, video = list(state["prompts"].values())
    assert "shot_0003_unstyled" in styled["1"]["inputs"]["image"]
    assert styled["10"]["inputs"]["text"].startswith("Redraw this image")
    assert "2D cartoon animation" in video["10"]["inputs"]["text"]
    assert cv2.imread("work/03_frames/shot_0003.png").shape[:2] == (720, 1280)


def duration(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout)


def test_character_voices(tmp_path, servers, monkeypatch, capsys):
    addr, state = servers
    state["fail_once"].clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "workflows").mkdir()
    for name, wf in (("wan_i2v", api_workflow("wan")), ("ltx_dialogue", api_workflow("ltx")), ("tts", tts_workflow())):
        (tmp_path / f"workflows/{name}.json").write_text(json.dumps(wf))
    (tmp_path / "voices").mkdir()
    shutil.copy(tmp_path / "media/line.flac", tmp_path / "voices/mara.flac")
    (tmp_path / "config.toml").write_text(
        f'comfy_server = "{addr}"\nreframe = "blur"\n[characters]\nMara = "silver bob"\nDex = "beard"\n'
        '[voices]\nMara = "voices/mara.flac"\n')
    assert main(["plan", "--no-vlm"]) == 0
    path = tmp_path / "work/shot_list.json"
    shots = json.loads(path.read_text())
    # 1: Mara speaks (named). 2: Dex speaks but has no voice clip -> LTX as before. 3: nobody speaks.
    shots[0].update(dialogue_line="You came back.", speaker="mara", workflow_type="ltx_dialogue", duration_s=1.0)
    shots[1].update(dialogue_line="I did.", speaker="Dex", speaker_voice="gruff voice", workflow_type="ltx_dialogue")
    path.write_text(json.dumps(shots))

    assert main(["render"]) == 0
    sent = list(state["prompts"].values())
    tts = [w for w in sent if w["20"]["class_type"] == "SaveAudio"]
    assert len(tts) == 1 and sent[0] is tts[0]                       # voices are made first
    assert tts[0]["10"]["inputs"] == {"text": "You came back.", "seed": 7}   # seed kept for a steady delivery
    assert tts[0]["1"]["inputs"]["audio"] == "directorai_voice_Mara.flac"
    by_shot = {w["1"]["inputs"]["image"]: w for w in sent if "image" in w["1"]["inputs"]}
    one, two = by_shot["directorai_shot_0001.png"], by_shot["directorai_shot_0002.png"]
    assert one["20"]["class_type"] == "wan" and "says in a" not in one["10"]["inputs"]["text"]
    assert one["12"]["inputs"]["length"] == 41                       # 2.0 s line + 0.4 s, not the shot's 1 s
    assert two["20"]["class_type"] == "ltx" and 'gruff voice: "I did."' in two["10"]["inputs"]["text"]
    assert (tmp_path / "work/04_voice/shot_0001.flac").exists()

    # the line is laid over the clip, which is held on its last frame until the line is over
    assert main(["assemble"]) == 0
    assert "Mara's line" in capsys.readouterr().out
    assert 2.2 < duration("work/05_normalized/shot_0001.mp4") < 2.5
    assert 0.9 < duration("work/05_normalized/shot_0003.mp4") < 1.1

    # nothing is redone until the line, the speaker or the voice clip changes
    n = len(state["prompts"])
    assert main(["render"]) == 0 and len(state["prompts"]) == n
    shots[0]["dialogue_line"] = "You came back, then."
    path.write_text(json.dumps(shots))
    assert main(["render"]) == 0 and len(state["prompts"]) == n + 1
    assert list(state["prompts"].values())[-1]["10"]["inputs"]["text"] == "You came back, then."
    assert main(["assemble"]) == 0 and "[conform 1/3]" in capsys.readouterr().out

    # with the line removed, the clip goes back to its own length and silence
    shots[0]["dialogue_line"] = ""
    path.write_text(json.dumps(shots))
    assert main(["assemble"]) == 0
    assert 0.9 < duration("work/05_normalized/shot_0001.mp4") < 1.1

    # a missing voice clip fails that shot's voice only, and says so
    shots[0]["dialogue_line"] = "Again."
    path.write_text(json.dumps(shots))
    (tmp_path / "voices/mara.flac").unlink()
    assert main(["render"]) == 1
    assert "voice clip for Mara is missing" in capsys.readouterr().out


def test_upscale(tmp_path, servers, monkeypatch):
    addr, state = servers
    state["fail_once"].clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows/wan_i2v.json").write_text(json.dumps(api_workflow("wan")))
    (tmp_path / "workflows/upscale.json").write_text(json.dumps({
        "1": {"class_type": "LoadVideo", "inputs": {"file": ""}, "_meta": {"title": "INPUT_VIDEO"}},
        "20": {"class_type": "upscale", "inputs": {}, "_meta": {"title": "OUTPUT_VIDEO"}}}))
    (tmp_path / "config.toml").write_text(f'comfy_server = "{addr}"\nreframe = "blur"\n')
    assert main(["plan", "--no-vlm"]) == 0

    # clips first, then every clip through the upscaler
    assert main(["render", "--shots", "shot_0001", "shot_0002"]) == 0
    sent = list(state["prompts"].values())
    assert [w["20"]["class_type"] for w in sent] == ["wan", "wan", "upscale", "upscale"]
    assert sent[2]["1"]["inputs"]["file"] == "directorai_shot_0001.mp4"
    assert sorted(p.name for p in (tmp_path / "work/04_upscaled").iterdir()) == ["shot_0001.mp4", "shot_0002.mp4"]
    assert main(["render", "--shots", "shot_0001", "shot_0002"]) == 0 and len(state["prompts"]) == 4

    # a redone clip is upscaled again; the movie is built from the upscaled clips
    assert main(["render", "--shots", "shot_0001", "--redo"]) == 0
    assert [w["20"]["class_type"] for w in list(state["prompts"].values())[4:]] == ["wan", "upscale"]
    from directorai.config import load_config
    from directorai.render import final_clip
    assert final_clip(load_config(None), {"shot_id": "shot_0001"}).parent.name == "04_upscaled"
    assert final_clip(load_config(None), {"shot_id": "shot_0003"}).parent.name == "04_clips"
    assert main(["assemble"]) == 0 and (tmp_path / "output/rough_cut.mp4").exists()


def test_lipsync_voice_through_ltx(tmp_path, servers, monkeypatch, capsys):
    addr, state = servers
    state["fail_once"].clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "workflows").mkdir()
    ltx = api_workflow("ltx")
    del ltx["12"]                                    # this graph takes seconds, not frames
    ltx["2"] = {"class_type": "LoadAudio", "inputs": {"audio": "ref.mp3"}, "_meta": {"title": "VOICE_SAMPLE"}}
    ltx["13"] = {"class_type": "PrimitiveFloat", "inputs": {"value": 10.0}, "_meta": {"title": "DURATION"}}
    for name, wf in (("wan_i2v", api_workflow("wan")), ("ltx_dialogue", ltx), ("tts", tts_workflow())):
        (tmp_path / f"workflows/{name}.json").write_text(json.dumps(wf))
    (tmp_path / "voices").mkdir()
    shutil.copy(tmp_path / "media/line.flac", tmp_path / "voices/mara.flac")
    (tmp_path / "config.toml").write_text(
        f'comfy_server = "{addr}"\nreframe = "blur"\nstyle_prompt = "anime"\n[voices]\nMara = "voices/mara.flac"\n')
    assert main(["plan", "--no-vlm"]) == 0
    path = tmp_path / "work/shot_list.json"
    shots = json.loads(path.read_text())
    shots[0].update(motion_prompt="She turns", dialogue_line="You came back.", speaker="Mara", duration_s=4.0)
    shots[1].update(dialogue_line="Who?", speaker="Dex", workflow_type="ltx_dialogue")   # no voice clip: plain LTX
    path.write_text(json.dumps(shots))

    assert main(["render"]) == 0
    out = capsys.readouterr().out
    assert "spoken in Mara's voice clip (mara.flac)" in out and "NOT in a character's voice: 'Dex' has no voice clip" in out
    sent = list(state["prompts"].values())
    assert not any(w["20"]["class_type"] == "SaveAudio" for w in sent)       # the video model speaks; no TTS pass
    by_shot = {w["1"]["inputs"]["image"]: w for w in sent}
    one, two = by_shot["directorai_shot_0001.png"], by_shot["directorai_shot_0002.png"]
    assert one["20"]["class_type"] == "ltx" and one["2"]["inputs"]["audio"] == "directorai_voice_Mara.flac"
    # the picture is told that she talks: without it the line is heard over a closed mouth
    assert one["10"]["inputs"]["text"].startswith("[VISUAL]: She turns. Mara is talking the whole time: the mouth opens and closes naturally, "
                                                  "lips and jaw moving in time with every word. anime\n[SPEECH]: You came back.\n[SOUNDS]: ")
    assert one["13"]["inputs"]["value"] == 4.0
    assert two["20"]["class_type"] == "ltx" and two["2"]["inputs"]["audio"] == "ref.mp3" and '"Who?"' in two["10"]["inputs"]["text"]
    assert by_shot["directorai_shot_0003.png"]["20"]["class_type"] == "wan"

    assert main(["assemble"]) == 0                   # the clip keeps the sound it was generated with
    assert 0.9 < duration("work/05_normalized/shot_0001.mp4") < 1.1


def silences(path):
    """[(start, end)] of the silent stretches in a file's sound."""
    err = subprocess.run(["ffmpeg", "-v", "info", "-i", str(path), "-af", "silencedetect=n=-45dB:d=0.1", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    import re
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    return list(zip(starts, ends + [duration(path)] * (len(starts) - len(ends))))


def grab(path, t):
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1", "-f", "image2pipe",
                          "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    return cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR).astype(int)


def test_planner_separates_captions_and_thoughts(tmp_path, servers, monkeypatch):
    addr, state = servers
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "config.toml").write_text(
        f'comfy_server = "{addr}"\nollama_url = "http://{addr}"\npanel_detector = "gutters"\n[characters]\nMara = "silver bob"\n')
    state["replies"] = [
        {"workflow_type": "wan_i2v", "motion_prompt": "Rain on the window", "narration": "Later that night."},
        # the model filed the thought as speech too: it must not become a lip-synced line
        {"workflow_type": "ltx_dialogue", "motion_prompt": "She frowns", "dialogue_line": "He lied.", "speaker": "Mara",
         "thought": "He  lied.", "thinker": "Mara", "characters": ["Mara"]},
        {"workflow_type": "ltx_dialogue", "motion_prompt": "She turns", "dialogue_line": "Get out.", "speaker": "Mara",
         "narration": "She had waited long enough.", "thinker": "Mara"},
    ]
    assert main(["plan"]) == 0
    one, two, three = json.loads((tmp_path / "work/shot_list.json").read_text())
    assert (one["narration"], one["thought"], one["dialogue_line"], one["workflow_type"]) == ("Later that night.", "", "", "wan_i2v")
    assert (two["thought"], two["thinker"], two["dialogue_line"], two["speaker"], two["workflow_type"]) == ("He  lied.", "Mara", "", "", "wan_i2v")
    assert (three["dialogue_line"], three["narration"], three["thinker"], three["workflow_type"]) == (
        "Get out.", "She had waited long enough.", "", "ltx_dialogue")
    assert "captions and thoughts already used" in state["ollama_calls"][2]
    used = state["ollama_calls"][2].split("already used")[1]
    assert "- Later that night." in used and "- He  lied." in used


def test_captions_and_thoughts(tmp_path, servers, monkeypatch, capsys):
    addr, state = servers
    state["fail_once"].clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "workflows").mkdir()
    ltx = api_workflow("ltx")
    ltx["2"] = {"class_type": "LoadAudio", "inputs": {"audio": "ref.mp3"}, "_meta": {"title": "VOICE_SAMPLE"}}
    for name, wf in (("wan_i2v", api_workflow("wan")), ("ltx_dialogue", ltx), ("tts", tts_workflow())):
        (tmp_path / f"workflows/{name}.json").write_text(json.dumps(wf))
    (tmp_path / "voices").mkdir()
    for who in ("mara", "narrator"):
        shutil.copy(tmp_path / "media/line.flac", tmp_path / f"voices/{who}.flac")
    config = (f'comfy_server = "{addr}"\nreframe = "blur"\n'
              '[voices]\nMara = "voices/mara.flac"\nNarrator = "voices/narrator.flac"\n')
    (tmp_path / "config.toml").write_text(config)
    assert main(["plan", "--no-vlm"]) == 0
    path = tmp_path / "work/shot_list.json"
    shots = json.loads(path.read_text())
    # 1: a caption, then Mara's thought; nobody speaks.  2: a caption, then Mara says a line out loud.
    # 3: Dex's thought, and Dex has no voice clip.  (A shot list from before this feature has none of these keys.)
    shots[0].update(narration="Later that night.", thought="He lied.", thinker="mara", workflow_type="ltx_dialogue", duration_s=2.0)
    shots[1].update(narration="She had waited long enough.", dialogue_line="Get out.", speaker="Mara")
    shots[2].update(thought="Not again.", thinker="Dex")
    path.write_text(json.dumps(shots))

    assert main(["render"]) == 0
    out = capsys.readouterr().out
    assert "1 caption(s) / thought(s) have no voice" in out and "shown as on-screen text" in out and "shot_0003 thought" in out
    sent = list(state["prompts"].values())
    tts = [w for w in sent if w["20"]["class_type"] == "SaveAudio"]
    assert [(w["10"]["inputs"]["text"], w["1"]["inputs"]["audio"]) for w in tts] == [
        ("Later that night.", "directorai_voice_Narrator.flac"), ("He lied.", "directorai_voice_Mara.flac"),
        ("She had waited long enough.", "directorai_voice_Narrator.flac")]       # the spoken line is left to LTX
    by_shot = {w["1"]["inputs"]["image"]: w for w in sent if "image" in w["1"]["inputs"]}
    one, two, three = (by_shot[f"directorai_shot_000{i}.png"] for i in (1, 2, 3))
    # heard-only text never reaches the lip-sync graph, and the picture is told nobody talks
    assert one["20"]["class_type"] == "wan" and three["20"]["class_type"] == "wan"
    assert "Nobody is speaking, mouths stay closed" in one["10"]["inputs"]["text"]
    assert "Later that night" not in one["10"]["inputs"]["text"] and "He lied" not in one["10"]["inputs"]["text"]
    assert one["12"]["inputs"]["length"] == 77        # 2 s caption + pause + 2 s thought, not the shot's 2 s
    assert two["20"]["class_type"] == "ltx" and two["2"]["inputs"]["audio"] == "directorai_voice_Mara.flac"
    assert "[SPEECH]: Get out." in two["10"]["inputs"]["text"] and "waited" not in two["10"]["inputs"]["text"]
    assert "mouths stay closed" not in two["10"]["inputs"]["text"]
    for name in ("shot_0001.narration.flac", "shot_0001.thought.flac", "shot_0002.narration.flac"):
        assert (tmp_path / "work/04_voice" / name).exists()
    assert not (tmp_path / "work/04_voice/shot_0002.flac").exists()

    assert main(["assemble"]) == 0
    out = capsys.readouterr().out
    assert "shot_0001.mp4 + narration, thought" in out
    norm = tmp_path / "work/05_normalized"
    # 1: caption 0-2 s, thought 2.25-4.25 s, over a 1 s clip held on its last frame
    assert 4.45 < duration(norm / "shot_0001.mp4") < 4.7
    gaps = silences(norm / "shot_0001.mp4")
    assert abs(gaps[0][0] - 2.0) < 0.08 and abs(gaps[0][1] - 2.25) < 0.08 and abs(gaps[1][0] - 4.25) < 0.08
    # 2: the talking clip waits on its first frame for the caption, then plays with its own sound in sync
    assert 3.15 < duration(norm / "shot_0002.mp4") < 3.4
    gaps = silences(norm / "shot_0002.mp4")
    assert len(gaps) == 1 and abs(gaps[0][0] - 2.0) < 0.08 and abs(gaps[0][1] - 2.25) < 0.08
    assert np.abs(grab(norm / "shot_0002.mp4", 0.1) - grab(norm / "shot_0002.mp4", 2.0)).mean() < 2     # held
    assert np.abs(grab(norm / "shot_0002.mp4", 2.3) - grab(norm / "shot_0002.mp4", 3.0)).mean() > 2     # moving
    # 3: no voice for Dex, so his thought is drawn on the picture for a readable two seconds
    assert 2.2 < duration(norm / "shot_0003.mp4") < 2.45
    assert "Dialogue: 0,0:00:00.00,0:00:02.00,thought,,0,0,0,,Not again." in (norm / "shot_0003.ass").read_text()
    assert not (norm / "shot_0001.ass").exists()       # voiced text is not also drawn, by default

    srt = (tmp_path / "output/rough_cut.srt").read_text()
    assert "[assemble] Subtitles (5 lines" in out
    blocks = [b.splitlines()[1:] for b in srt.strip().split("\n\n")]
    assert [b[1] for b in blocks] == ["Later that night.", "<i>He lied.</i>", "She had waited long enough.",
                                      "MARA: Get out.", "<i>Not again.</i>"]
    assert blocks[0][0] == "00:00:00,000 --> 00:00:02,000" and blocks[1][0] == "00:00:02,250 --> 00:00:04,250"
    start = float(blocks[3][0][6:8]) + float(blocks[3][0][9:12]) / 1000        # shot 2 starts ~4.55, its line 2.25 later
    assert 6.6 < start < 7.0

    # nothing is redone when nothing changed
    n = len(state["prompts"])
    assert main(["render"]) == 0 and len(state["prompts"]) == n
    assert main(["assemble"]) == 0 and "[conform" not in capsys.readouterr().out

    # "always": voiced captions are drawn as well; the drawn text sits low on the picture
    (tmp_path / "config.toml").write_text('voiceover_text = "always"\n' + config)
    assert main(["assemble"]) == 0
    assert "Later that night." in (norm / "shot_0001.ass").read_text()
    with_text, raw = grab(norm / "shot_0001.mp4", 1.0), grab(norm / "shot_0001.mp4", 2.1)
    h = raw.shape[0]
    assert np.abs(with_text[: h // 2] - raw[: h // 2]).mean() < 0.5 < 2 < np.abs(with_text[h * 3 // 4:] - raw[h * 3 // 4:]).mean()

    # "never": voice only, and text that has no voice is left out, so shot 3 is its plain 1 s again
    (tmp_path / "config.toml").write_text('voiceover_text = "never"\n' + config)
    assert main(["assemble"]) == 0
    assert 0.9 < duration(norm / "shot_0003.mp4") < 1.1
    assert 4.45 < duration(norm / "shot_0001.mp4") < 4.7
    assert "Not again" not in (tmp_path / "output/rough_cut.srt").read_text()

    # editing a caption re-voices just that caption
    shots[0]["narration"] = "Much later."
    path.write_text(json.dumps(shots))
    (tmp_path / "config.toml").write_text(config)
    assert main(["render"]) == 0 and len(state["prompts"]) == n + 1
    assert list(state["prompts"].values())[-1]["10"]["inputs"]["text"] == "Much later."


def test_captions_without_a_voice_graph(tmp_path, servers, monkeypatch, capsys):
    """No TTS graph at all: nothing fails, captions and thoughts become on-screen text."""
    addr, state = servers
    state["fail_once"].clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows/wan_i2v.json").write_text(json.dumps(api_workflow("wan")))
    (tmp_path / "config.toml").write_text(f'comfy_server = "{addr}"\nreframe = "blur"\n')
    assert main(["plan", "--no-vlm"]) == 0
    path = tmp_path / "work/shot_list.json"
    shots = json.loads(path.read_text())
    shots[0].update(narration="A long caption that takes a while to read, with quite a few words in it, you see.", thought="Hm.")
    path.write_text(json.dumps(shots))
    assert main(["render"]) == 0
    assert "2 caption(s) / thought(s) have no voice because there is no 'Character voices' graph" in capsys.readouterr().out
    assert main(["assemble"]) == 0
    ass = (tmp_path / "work/05_normalized/shot_0001.ass").read_text()
    assert ",narration,,0,0,0,,A long caption" in ass and ",thought,,0,0,0,,Hm." in ass
    assert 10.0 < duration("work/05_normalized/shot_0001.mp4") < 10.6     # 17 words ~7.3 s, pause, 2 s
    assert 0.9 < duration("work/05_normalized/shot_0002.mp4") < 1.1


def test_character_references(tmp_path, servers, monkeypatch, capsys):
    """A character who comes into view without being in the panel is drawn from their reference picture."""
    addr, state = servers
    state["fail_once"].clear()
    state["replies"] = [{"workflow_type": "wan_i2v", "motion_prompt": "She looks up", "characters": ["Mara"],
                         "reveals": ["dex", "Mara", "Nobody"], "duration_s": 4}]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    for d in ("input", "workflows", "references"):
        (tmp_path / d).mkdir()
    cv2.imwrite("input/page1.png", make_page())
    cv2.imwrite("references/Dex__Armor.png", art(5))
    cv2.imwrite("references/Mara.png", art(6))
    (tmp_path / "workflows/wan_i2v.json").write_text(json.dumps(api_workflow("wan")))
    config = (f'comfy_server = "{addr}"\nollama_url = "http://{addr}"\nreframe = "blur"\n'
              '[characters]\nMara = "silver bob"\nDex = "tall, grey beard"\n'
              '[looks]\n"Dex/Armor" = "dented steel armor"\n"Mara/Gown" = "red evening gown"\n'
              '[references]\nMara = "references/Mara.png"\n"Dex/Armor" = "references/Dex__Armor.png"\n')
    (tmp_path / "config.toml").write_text(config)
    assert main(["plan"]) == 0
    shots = json.loads((tmp_path / "work/shot_list.json").read_text())
    # someone in the panel is not also "coming into view"; unknown names are dropped when rendering
    assert shots[0]["characters"] == ["Mara"] and shots[0]["reveals"] == ["dex", "Nobody"]
    shots[0]["looks"] = {"Dex": "armor", "Mara": "Gown"}
    shots[1]["reveals"] = []
    (tmp_path / "work/shot_list.json").write_text(json.dumps(shots))

    # without the graphs the character is only described in words, and the log says why
    assert main(["render", "--shots", "shot_0001", "shot_0002"]) == 0
    out = capsys.readouterr().out
    assert "using the prompt only" in out and "reveal.json is not present" in out and "shot_0001" in out
    text = {w["1"]["inputs"]["image"]: w["10"]["inputs"]["text"] for w in state["prompts"].values()}
    one = text["directorai_shot_0001.png"]
    assert "Mara: silver bob. Mara is wearing: red evening gown." in one
    assert "The camera then moves to bring Dex into view. Dex: tall, grey beard. Dex is wearing: dented steel armor." in one
    assert "into view" not in text["directorai_shot_0002.png"]

    # with them, the last frame is drawn from the reference of the look worn, and the camera moves to it
    reveal = api_workflow("clean")
    reveal["1"]["_meta"]["title"] = "INPUT_IMAGE"
    reveal["2"] = {"class_type": "LoadImage", "inputs": {"image": ""}, "_meta": {"title": "CHARACTER_REF"}}
    (tmp_path / "workflows/reveal.json").write_text(json.dumps(reveal))
    (tmp_path / "workflows/wan_flf2v.json").write_text(json.dumps(api_workflow("flf")))
    state["prompts"].clear()
    assert main(["render", "--shots", "shot_0001", "--redo"]) == 0
    draw, video = list(state["prompts"].values())
    assert draw["1"]["inputs"]["image"] == "directorai_shot_0001.png" and draw["2"]["inputs"]["image"] == "directorai_ref_Dex__Armor.png"
    assert "character sheet of Dex" in draw["10"]["inputs"]["text"] and "dented steel armor" in draw["10"]["inputs"]["text"]
    assert video["20"]["class_type"] == "flf" and video["2"]["inputs"]["image"] == "directorai_shot_0001_end.png"
    assert cv2.imread("work/03_frames/shot_0001_end.png").shape[:2] == (720, 1280)
    # a shot nobody comes into still renders the plain way
    state["prompts"].clear()
    assert main(["render", "--shots", "shot_0002", "--redo"]) == 0
    assert [w["20"]["class_type"] for w in state["prompts"].values()] == ["wan"]


def test_strict_frame_and_smooth_motion(tmp_path, servers, monkeypatch, capsys):
    """Strict framing refuses an outpaint that redraws the panel; slow clips get in-between frames."""
    addr, state = servers
    state["fail_once"].clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    (tmp_path / "input").mkdir()
    cv2.imwrite("input/page1.png", make_page())
    (tmp_path / "workflows").mkdir()
    outpaint = api_workflow("clean")  # an outpaint graph that does not pad by itself, with an untitled prompt node
    outpaint["10"]["_meta"]["title"] = "Text Encode"
    outpaint["10"]["inputs"]["text"] = "Zoom out and widen this picture"
    (tmp_path / "workflows/outpaint.json").write_text(json.dumps(outpaint))
    (tmp_path / "workflows/wan_i2v.json").write_text(json.dumps(api_workflow("wan")))
    (tmp_path / "config.toml").write_text(f'comfy_server = "{addr}"\nfps = 25\n')
    assert main(["plan", "--no-vlm"]) == 0

    # the stand-in ComfyUI answers every outpaint with an unrelated picture: tried twice, then refused
    assert main(["render", "--shots", "shot_0001"]) == 0
    out = capsys.readouterr().out
    assert "redrew the panel" in out and "blurred edges" in out
    tries = [w for w in state["prompts"].values() if w["20"]["class_type"] == "SaveImage"]
    assert len(tries) == 2 and "grey bars only" in tries[0]["10"]["inputs"]["text"] and "Do not add any people" in tries[0]["10"]["inputs"]["text"]
    assert cv2.imread("work/03_frames/shot_0001.png").shape[:2] == (720, 1280)
    assert not list((tmp_path / "work/03_frames").glob("*_canvas.png")) and not list((tmp_path / "work/03_frames").glob("*_fit.png"))

    # the clip came back at 16 frames a second: building the movie adds in-between frames and says so
    assert main(["assemble"]) == 0
    assert "16 to 25 frames a second with in-between frames (ffmpeg)" in capsys.readouterr().out
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
                           "-of", "csv=p=0", "work/05_normalized/shot_0001.mp4"], capture_output=True, text=True).stdout.strip()
    assert rate == "25/1" and abs(duration("work/05_normalized/shot_0001.mp4") - 1.0) < 0.15
    (tmp_path / "config.toml").write_text(f'comfy_server = "{addr}"\nfps = 25\nsmooth_low_fps = false\n')
    assert main(["assemble"]) == 0
    assert "16 to 25 frames a second by repeating frames" in capsys.readouterr().out

    # with the Smooth motion graph the clip is interpolated right after it is made, before upscaling
    smooth = {"1": {"class_type": "LoadVideo", "inputs": {"file": ""}, "_meta": {"title": "INPUT_VIDEO"}},
              "20": {"class_type": "smooth", "inputs": {}, "_meta": {"title": "OUTPUT_VIDEO"}}}
    (tmp_path / "workflows/smooth.json").write_text(json.dumps(smooth))
    (tmp_path / "workflows/upscale.json").write_text(json.dumps({**smooth, "20": {**smooth["20"], "class_type": "upscale"}}))
    state["prompts"].clear()
    assert main(["render", "--shots", "shot_0001"]) == 0
    assert [w["20"]["class_type"] for w in state["prompts"].values()] == ["smooth", "upscale"]
    assert "[smooth 1/1] shot_0001 (generated at 16 frames a second" in capsys.readouterr().out
    assert (tmp_path / "work/04_smooth/shot_0001.mp4").exists() and (tmp_path / "work/04_upscaled/shot_0001.mp4").exists()
    state["prompts"].clear()
    assert main(["render", "--shots", "shot_0001"]) == 0 and not state["prompts"]  # nothing to redo
