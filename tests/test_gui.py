"""The GUI's HTTP API, driven end to end against the fake ComfyUI / Ollama servers."""
import json
import threading
import time
import zipfile

import cv2
import pytest
import requests

from directorai.config import Config, dumps_toml, load_config, save_config
from directorai.gui import make_server
from test_pipeline import api_workflow, servers, tts_workflow  # noqa: F401  (fixture)
from test_units import art, make_page


@pytest.fixture
def gui(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = make_server(None, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def wait_job(base, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        job = requests.get(base + "/api/job").json()
        if not job["running"]:
            return job
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_config_toml_roundtrip(tmp_path):
    cfg = Config(style_prompt='say "hi"\nline two \\ back', skip_pages=[5, "7-9"], detect_spreads=False,
                 characters={"Mara O'Neil": 'silver "bob"', "Dex": "beard"})
    cfg.workflows["ltx"] = "my ltx.json"
    path = tmp_path / "config.toml"
    save_config(cfg, path)
    assert load_config(path) == cfg
    assert dumps_toml(load_config(path)) == path.read_text()


def test_gui_full_flow(gui, servers, tmp_path):
    addr, state = servers
    state["fail_once"].clear()
    assert "DirectorAI" in requests.get(gui + "/").text

    # settings are validated and written to config.toml
    r = requests.post(gui + "/api/config", json={"comfy_server": addr, "ollama_url": f"http://{addr}", "reframe": "blur",
                                                 "skip_front_pages": 1, "skip_back_pages": 1, "characters": {"Mara": "silver bob"}})
    assert r.status_code == 200 and load_config(tmp_path / "config.toml").characters == {"Mara": "silver bob"}
    assert requests.post(gui + "/api/config", json={"reframe": "sideways"}).status_code == 400
    assert requests.post(gui + "/api/config", json={"fps": "fast"}).status_code == 400
    assert requests.post(gui + "/api/config", json={"voiceover_text": "sometimes"}).status_code == 400
    assert requests.post(gui + "/api/config", json={"voiceover_text": "always", "narrator": "Mara"}).status_code == 200
    assert requests.post(gui + "/api/config", json={"voiceover_text": "auto"}).json()["narrator"] == "Mara"
    assert load_config(tmp_path / "config.toml").reframe == "blur"

    # upload a 4-page book and a script; junk types are refused
    book = tmp_path / "b.cbz"
    with zipfile.ZipFile(book, "w") as zf:
        for i, img in enumerate([art(1), make_page(), art(2), art(3)], start=1):
            zf.writestr(f"{i}.png", cv2.imencode(".png", img)[1].tobytes())
    assert requests.post(gui + "/api/upload?name=book.cbz", data=book.read_bytes()).status_code == 200
    assert requests.post(gui + "/api/upload?name=script.md", data=b"PAGE 1\nHIM: Hello there").status_code == 200
    assert requests.post(gui + "/api/upload?name=evil.exe", data=b"x").status_code == 400
    assert requests.post(gui + "/api/upload?name=..%2F..%2Fescape.md", data=b"x").status_code == 200
    assert (tmp_path / "input/escape.md").exists() and not (tmp_path.parent / "escape.md").exists()
    requests.post(gui + "/api/input/delete", json={"name": "escape.md"})
    st = requests.get(gui + "/api/state").json()
    assert [(f["name"], f["kind"]) for f in st["files"]] == [("book.cbz", "book"), ("script.md", "script")]

    # page thumbnails for the Pages step
    pages = requests.get(gui + "/api/book").json()[0]["pages"]
    assert [p["n"] for p in pages] == [1, 2, 3, 4]
    assert requests.get(gui + pages[0]["thumb"]).headers["Content-Type"] == "image/jpeg"
    requests.post(gui + "/api/config", json={"skip_pages": [3]})

    # graphs: a normal UI save is refused with a useful message, a titled API export is accepted
    r = requests.post(gui + "/api/workflow?key=wan_i2v", data=json.dumps({"nodes": [], "links": []}))
    assert r.status_code == 400 and "Export (API)" in r.json()["error"]
    bad = api_workflow("wan")
    bad["10"]["_meta"]["title"] = "whatever"
    assert "POSITIVE_PROMPT" in requests.post(gui + "/api/workflow?key=wan_i2v", data=json.dumps(bad)).json()["problems"][0]
    assert requests.post(gui + "/api/workflow?key=wan_i2v", data=json.dumps(api_workflow("wan"))).json()["problems"] == []
    wf = {w["key"]: w for w in requests.get(gui + "/api/state").json()["workflows"]}
    assert wf["wan_i2v"]["exists"] and wf["wan_i2v"]["required"] and not wf["outpaint"]["required"]
    checks = {c["label"]: c for c in requests.get(gui + "/api/checks").json()}
    assert checks[f"ComfyUI at {addr}"]["ok"] and checks["workflow wan_i2v"]["ok"]

    # plan -> only page 2 survives (covers 1 and 4, ad 3) -> 3 shots
    assert requests.post(gui + "/api/job", json={"command": "plan"}).status_code == 200
    job = wait_job(gui)
    assert job["returncode"] == 0, job["lines"]
    assert any("skipping page(s) 3" in line for line in job["lines"])
    data = requests.get(gui + "/api/shots").json()
    assert len(data["shots"]) == 3 and data["media"]["shot_0001"]["panel"] and not data["media"]["shot_0001"]["clip"]

    # edit a shot, drop one, save; bad saves are refused
    shots = data["shots"]
    shots[0]["motion_prompt"] = "Edited by hand"
    del shots[2]
    assert requests.post(gui + "/api/shots", json={"shots": shots}).status_code == 200
    assert requests.post(gui + "/api/shots", json={"shots": [shots[0], shots[0]]}).status_code == 400

    # render one shot, then everything, then build the movie
    requests.post(gui + "/api/job", json={"command": "render", "options": {"shots": ["shot_0001"]}})
    assert requests.post(gui + "/api/job", json={"command": "assemble"}).status_code in (200, 409)
    assert wait_job(gui)["returncode"] == 0
    sent = [w["10"]["inputs"]["text"] for w in state["prompts"].values()]
    assert any(t.startswith("Edited by hand") for t in sent)
    requests.post(gui + "/api/job", json={"command": "run"})
    job = wait_job(gui)
    assert job["returncode"] == 0, job["lines"]
    st = requests.get(gui + "/api/state").json()
    assert st["movie"] and st["edl"]

    # the movie is served with range support for the player
    r = requests.get(gui + st["movie"]["url"], headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100 and r.headers["Content-Range"].startswith("bytes 0-99/")
    assert requests.get(gui + st["movie"]["url"]).headers["Content-Type"] == "video/mp4"

    # nothing outside work/ and output/ is served; other sites cannot call the API
    assert requests.get(gui + "/file/config.toml").status_code == 404
    assert requests.get(gui + "/file/../../etc/passwd").status_code == 404
    assert requests.get(gui + "/file//etc/passwd").status_code == 404
    assert requests.post(gui + "/api/config", json={}, headers={"Origin": "http://evil.example"}).status_code == 403
    assert requests.get(gui + "/api/state", headers={"Host": "evil.example"}).status_code == 403
    assert requests.post(gui + "/api/job", json={"command": "rm -rf"}).status_code == 400
    assert requests.post(gui + "/api/job", json={"command": "render", "options": {"shots": ["--redo; x"]}}).status_code == 400


def test_gui_voices(gui, tmp_path):
    # a voice clip is stored under voices/ and tied to the character in config.toml
    assert requests.post(gui + "/api/voice?name=Mara%20O'Neil&file=take%203.WAV", data=b"RIFFfake").status_code == 200
    cfg = load_config(tmp_path / "config.toml")
    assert cfg.voices == {"Mara O'Neil": "voices/Mara_O_Neil.wav"} and (tmp_path / "voices/Mara_O_Neil.wav").read_bytes() == b"RIFFfake"
    st = requests.get(gui + "/api/state").json()
    assert requests.get(gui + st["voice_clips"]["Mara O'Neil"]["url"]).content == b"RIFFfake"
    assert requests.post(gui + "/api/voice?name=Dex&file=notes.txt", data=b"x").status_code == 400
    assert requests.post(gui + "/api/voice?name=&file=a.wav", data=b"x").status_code == 400
    assert requests.post(gui + "/api/voice?name=..%2F..%2Fup&file=a.wav", data=b"x").status_code == 200
    assert (tmp_path / "voices/______up.wav").exists() and not (tmp_path.parent / "up.wav").exists()

    # the voice graph is one more slot, checked for its titles like the others
    bad = tts_workflow()
    bad["1"]["_meta"]["title"] = "Load Audio"
    assert "VOICE_SAMPLE" in requests.post(gui + "/api/workflow?key=tts", data=json.dumps(bad)).json()["problems"][0]
    assert requests.post(gui + "/api/workflow?key=tts", data=json.dumps(tts_workflow())).json()["problems"] == []
    checks = {c["label"]: c for c in requests.get(gui + "/api/checks").json()}
    assert checks["workflow tts"]["ok"] and checks["voice clip for Mara O'Neil"]["ok"]

    assert requests.post(gui + "/api/voice/delete", json={"name": "Mara O'Neil"}).status_code == 200
    assert "Mara O'Neil" not in load_config(tmp_path / "config.toml").voices and not (tmp_path / "voices/Mara_O_Neil.wav").exists()
