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
from directorai.projects import ensure_project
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


P = "projects/my_first_project"  # the project a new folder starts with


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

    # settings are validated and written: the comic's own to its project, the shared ones to config.toml
    r = requests.post(gui + "/api/config", json={"comfy_server": addr, "ollama_url": f"http://{addr}", "reframe": "blur",
                                                 "skip_front_pages": 1, "skip_back_pages": 1, "characters": {"Mara": "silver bob"}})
    assert r.status_code == 200 and load_config(tmp_path / "config.toml").characters == {"Mara": "silver bob"}
    assert requests.post(gui + "/api/config", json={"reframe": "sideways"}).status_code == 400
    assert requests.post(gui + "/api/config", json={"fps": "fast"}).status_code == 400
    assert requests.post(gui + "/api/config", json={"voiceover_text": "sometimes"}).status_code == 400
    assert requests.post(gui + "/api/config", json={"voiceover_text": "always", "narrator": "Mara"}).status_code == 200
    assert requests.post(gui + "/api/config", json={"voiceover_text": "auto"}).json()["narrator"] == "Mara"
    assert load_config(tmp_path / "config.toml").reframe == "blur"
    assert "reframe" not in (tmp_path / "config.toml").read_text() and addr in (tmp_path / "config.toml").read_text()
    assert 'reframe = "blur"' in (tmp_path / P / "project.toml").read_text()
    assert requests.post(gui + "/api/config", json={"work_dir": "elsewhere"}).status_code == 400

    # upload a 4-page book and a script; junk types are refused
    book = tmp_path / "b.cbz"
    with zipfile.ZipFile(book, "w") as zf:
        for i, img in enumerate([art(1), make_page(), art(2), art(3)], start=1):
            zf.writestr(f"{i}.png", cv2.imencode(".png", img)[1].tobytes())
    assert requests.post(gui + "/api/upload?name=book.cbz", data=book.read_bytes()).status_code == 200
    assert requests.post(gui + "/api/upload?name=script.md", data=b"PAGE 1\nHIM: Hello there").status_code == 200
    assert requests.post(gui + "/api/upload?name=evil.exe", data=b"x").status_code == 400
    assert requests.post(gui + "/api/upload?name=..%2F..%2Fescape.md", data=b"x").status_code == 200
    assert (tmp_path / P / "input/escape.md").exists() and not (tmp_path.parent / "escape.md").exists()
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
    assert cfg.voices == {"Mara O'Neil": P + "/voices/Mara_O_Neil.wav"} and (tmp_path / P / "voices/Mara_O_Neil.wav").read_bytes() == b"RIFFfake"
    st = requests.get(gui + "/api/state").json()
    assert requests.get(gui + st["voice_clips"]["Mara O'Neil"]["url"]).content == b"RIFFfake"
    assert requests.post(gui + "/api/voice?name=Dex&file=notes.txt", data=b"x").status_code == 400
    assert requests.post(gui + "/api/voice?name=&file=a.wav", data=b"x").status_code == 400
    assert requests.post(gui + "/api/voice?name=..%2F..%2Fup&file=a.wav", data=b"x").status_code == 200
    assert (tmp_path / P / "voices/______up.wav").exists() and not (tmp_path.parent / "up.wav").exists()

    # the voice graph is one more slot, checked for its titles like the others
    bad = tts_workflow()
    bad["1"]["_meta"]["title"] = "Load Audio"
    assert "VOICE_SAMPLE" in requests.post(gui + "/api/workflow?key=tts", data=json.dumps(bad)).json()["problems"][0]
    assert requests.post(gui + "/api/workflow?key=tts", data=json.dumps(tts_workflow())).json()["problems"] == []
    checks = {c["label"]: c for c in requests.get(gui + "/api/checks").json()}
    assert checks["workflow tts"]["ok"] and checks["voice clip for Mara O'Neil"]["ok"]

    assert requests.post(gui + "/api/voice/delete", json={"name": "Mara O'Neil"}).status_code == 200
    assert "Mara O'Neil" not in load_config(tmp_path / "config.toml").voices and not (tmp_path / P / "voices/Mara_O_Neil.wav").exists()


def test_old_layout_becomes_a_project(tmp_path, monkeypatch):
    # a folder from before projects: everything next to config.toml, paths written relative to it
    monkeypatch.chdir(tmp_path)
    for d in ("input", "work/02_panels", "work/04_voice", "voices"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "input/Night Shift #3.pdf").write_bytes(b"%PDF")
    (tmp_path / "work/02_panels/p0001_panel01.png").write_bytes(b"png")
    (tmp_path / "voices/Dex.mp3").write_bytes(b"mp3")
    (tmp_path / "work/shot_list.json").write_text(json.dumps([{"shot_id": "shot_0001", "panel_path": "work/02_panels/p0001_panel01.png"}]))
    (tmp_path / "work/04_voice/shot_0001.json").write_text(json.dumps({"line": "Hi", "sample": "voices/Dex.mp3"}))
    save_config(Config(width=1920, height=1080, comfy_server="10.0.0.2:8188", voices={"Dex": "voices/Dex.mp3"}), tmp_path / "config.toml")

    cfg = ensure_project(tmp_path / "config.toml")
    here = "projects/Night_Shift_3"
    assert cfg.project == "Night_Shift_3" and cfg.work_dir.as_posix() == here + "/work"
    assert not any((tmp_path / d).exists() for d in ("input", "work", "voices", "output"))
    assert sorted(p.name for p in (tmp_path / here).iterdir()) == ["input", "output", "project.toml", "references", "voices", "work"]
    shot = json.loads(cfg.shot_list_path.read_text())[0]
    assert shot["panel_path"] == here + "/work/02_panels/p0001_panel01.png" and (tmp_path / shot["panel_path"]).is_file()
    assert json.loads((cfg.voice_dir / "shot_0001.json").read_text())["sample"] == here + "/voices/Dex.mp3"
    assert cfg.voices == {"Dex": here + "/voices/Dex.mp3"} and (tmp_path / cfg.voices["Dex"]).is_file()
    # nothing is lost from the settings, and a second start changes nothing
    again = ensure_project(tmp_path / "config.toml")
    assert again == cfg and (again.width, again.comfy_server) == (1920, "10.0.0.2:8188")
    assert "width" not in (tmp_path / "config.toml").read_text()


def test_gui_projects(gui, tmp_path):
    st = requests.get(gui + "/api/state").json()
    assert (st["project"], st["projects"]) == ("my_first_project", ["my_first_project"])
    requests.post(gui + "/api/config", json={"width": 1920, "height": 1080, "characters": {"Mara": "silver bob"}, "comfy_server": "10.0.0.2:8188"})
    requests.post(gui + "/api/upload?name=script.md", data=b"PAGE 1")
    requests.post(gui + "/api/voice?name=Mara&file=a.wav", data=b"RIFF")
    shots = [{"shot_id": "shot_0001", "panel_path": P + "/work/02_panels/a.png"}]
    assert requests.post(gui + "/api/shots", json={"shots": shots, "project": "my_first_project"}).status_code == 200

    # a new project starts empty, with its own folders, and keeps the look and the connections
    assert requests.post(gui + "/api/project/new", json={"name": "Issue #4"}).status_code == 200
    st = requests.get(gui + "/api/state").json()
    assert (st["project"], st["projects"]) == ("Issue_4", ["Issue_4", "my_first_project"])
    assert st["files"] == [] and not st["has_shots"] and st["config"]["characters"] == {} and st["config"]["voices"] == {}
    assert (st["config"]["width"], st["config"]["comfy_server"]) == (1920, "10.0.0.2:8188")
    assert sorted(p.name for p in (tmp_path / "projects/Issue_4").iterdir()) == ["input", "output", "project.toml", "references", "voices", "work"]
    requests.post(gui + "/api/upload?name=other.md", data=b"PAGE 9")
    assert (tmp_path / "projects/Issue_4/input/other.md").exists()
    # a late save from the page of the project just left is refused, and names cannot collide
    assert requests.post(gui + "/api/shots", json={"shots": shots, "project": "my_first_project"}).status_code == 409
    assert requests.post(gui + "/api/project/new", json={"name": "issue 4"}).status_code == 400
    assert requests.post(gui + "/api/project/new", json={"name": "../.."}).status_code == 400
    assert requests.post(gui + "/api/project/open", json={"name": "nope"}).status_code == 400
    # files of a project that is not open are not served
    assert requests.get(gui + "/file/" + P + "/voices/Mara.wav").status_code == 404

    # switching back shows the first project untouched
    assert requests.post(gui + "/api/project/open", json={"name": "my_first_project"}).status_code == 200
    st = requests.get(gui + "/api/state").json()
    assert [f["name"] for f in st["files"]] == ["script.md"] and st["has_shots"] and st["config"]["characters"] == {"Mara": "silver bob"}
    assert requests.get(gui + st["voice_clips"]["Mara"]["url"]).content == b"RIFF"

    # renaming moves the folder and every path the project remembers
    assert requests.post(gui + "/api/project/rename", json={"name": "Issue_4"}).status_code == 400
    assert requests.post(gui + "/api/project/rename", json={"name": "Night Shift 3"}).status_code == 200
    st = requests.get(gui + "/api/state").json()
    assert (st["project"], st["projects"]) == ("Night_Shift_3", ["Issue_4", "Night_Shift_3"])
    assert st["config"]["voices"] == {"Mara": "projects/Night_Shift_3/voices/Mara.wav"}
    assert requests.get(gui + st["voice_clips"]["Mara"]["url"]).content == b"RIFF"
    assert requests.get(gui + "/api/shots").json()["shots"][0]["panel_path"] == "projects/Night_Shift_3/work/02_panels/a.png"
    assert not (tmp_path / P).exists()

    # the command line follows the open project, or the one it is told to use
    assert load_config(tmp_path / "config.toml").input_dir.as_posix() == "projects/Night_Shift_3/input"
    assert load_config(tmp_path / "config.toml", "Issue_4").input_dir.as_posix() == "projects/Issue_4/input"


def test_gui_character_references(gui, tmp_path):
    requests.post(gui + "/api/config", json={"characters": {"Mara": "silver bob", "Dex": ""}})
    # a picture for the usual look, and for a look of its own
    assert requests.post(gui + "/api/reference?name=mara&look=&file=sheet.PNG", data=b"png1").status_code == 200
    assert requests.post(gui + "/api/config", json={"looks": {"Mara/Tuxedo": "black tuxedo"}}).status_code == 200
    assert requests.post(gui + "/api/reference?name=Mara&look=Tuxedo&file=tux.jpg", data=b"jpg1").status_code == 200
    st = requests.get(gui + "/api/state").json()
    assert st["config"]["references"] == {"Mara": P + "/references/Mara.png", "Mara/Tuxedo": P + "/references/Mara__Tuxedo.jpg"}
    assert requests.get(gui + st["reference_files"]["Mara/Tuxedo"]["url"]).content == b"jpg1"
    checks = {c["label"]: c for c in requests.get(gui + "/api/checks").json()}
    assert checks["reference picture for Mara/Tuxedo"]["ok"] and "workflow reveal" in checks
    # replacing a picture with another file type leaves no stray file behind
    assert requests.post(gui + "/api/reference?name=Mara&look=&file=new.webp", data=b"webp").status_code == 200
    assert sorted(p.name for p in (tmp_path / P / "references").iterdir()) == ["Mara.webp", "Mara__Tuxedo.jpg"]
    # refused: unknown character, not a picture, a look name that would nest
    assert requests.post(gui + "/api/reference?name=Nobody&look=&file=a.png", data=b"x").status_code == 400
    assert requests.post(gui + "/api/reference?name=Dex&look=&file=a.txt", data=b"x").status_code == 400
    assert requests.post(gui + "/api/reference?name=Dex&look=a%2Fb&file=a.png", data=b"x").status_code == 400
    # removing the picture keeps the look; removing the look removes both
    requests.post(gui + "/api/reference/delete", json={"key": "Mara/Tuxedo"})
    cfg = load_config(tmp_path / "config.toml")
    assert cfg.looks == {"Mara/Tuxedo": "black tuxedo"} and list(cfg.references) == ["Mara"]
    assert not (tmp_path / P / "references/Mara__Tuxedo.jpg").exists()
    requests.post(gui + "/api/reference/delete", json={"key": "Mara/Tuxedo", "look_too": True})
    assert load_config(tmp_path / "config.toml").looks == {}
    # a renamed project still finds its pictures
    requests.post(gui + "/api/project/rename", json={"name": "Renamed"})
    st = requests.get(gui + "/api/state").json()
    assert requests.get(gui + st["reference_files"]["Mara"]["url"]).content == b"webp"
