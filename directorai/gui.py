"""Local web app: `directorai gui`. Serves one page plus a small JSON API on 127.0.0.1."""

from __future__ import annotations

import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from . import comfy, projects, refs, voice
from .checks import WORKFLOW_KEYS, required_workflows, run_checks
from .config import PROJECT_DIRS, Config, apply_dict, load_config, save_config, to_dict
from .ingest import IMAGE_EXTS, SCRIPT_EXTS, _is_page, natural_key
from .plan import load_shots, save_shots
from .render import TITLES, check_workflow, clip_path, end_frame_path, final_clip, frame_path

BOOK_EXTS = {".pdf", ".cbz", ".cbr"}
THUMB_H = 280
WORKFLOW_INFO = {
    "wan_i2v": ("Animate a panel", "Wan 2.2 image-to-video. The one graph you must have."),
    "clean": ("Remove word bubbles", "Image-edit graph that erases lettering before animation."),
    "outpaint": ("Extend to widescreen", "Outpaints each panel to 16:9. Needed when framing is set to Outpaint."),
    "restyle": ("Redraw in cartoon style", "Image-edit graph that repaints each frame in the movie's look."),
    "wan_flf": ("Bridge two panels", "Wan first/last-frame graph for motion that runs from one panel into the next."),
    "reveal": ("Bring in a character from their reference", "Image-edit graph with two picture inputs. When a shot moves to a character who is not in the panel, it draws them from their reference picture as the shot's last frame. Also needs “Bridge two panels”."),
    "ltx": ("Spoken dialogue", "LTX image-to-video with audio, for shots where a character speaks."),
    "smooth": ("Smooth motion", "Frame-interpolation graph. Adds in-between frames to clips generated at a lower frame rate than the movie (Wan makes 16 a second), so motion is fluid instead of jerky. Talking clips already at the movie's rate are not touched."),
    "upscale": ("Upscale the clips", "Video upscaling graph. Clips are generated small, then enlarged by this before the movie is built."),
    "tts": ("Character voices", "Voice-cloning text-to-speech. Reads captions and thoughts aloud, and spoken lines when the Spoken dialogue graph cannot use voice clips itself."),
}
JOB_COMMANDS = {"plan", "render", "assemble", "run"}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class Job:
    """One pipeline command running as a subprocess, with its output kept for the page."""

    def __init__(self, name: str, argv: list[str]):
        self.name = name
        self.lines: list[str] = []
        self.returncode: int | None = None
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", env=env)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        for line in self.proc.stdout:
            self.lines.append(line.rstrip("\n"))
        self.returncode = self.proc.wait()

    @property
    def running(self) -> bool:
        return self.returncode is None

    def stop(self) -> None:
        if self.running:
            self.proc.terminate()


class App:
    def __init__(self, config_path: Path | None):
        self.config_path = Path(config_path) if config_path else Path("config.toml")
        self.job: Job | None = None
        self.lock = threading.RLock()
        projects.ensure_project(self.config_path)

    # ------------------------------------------------------------ config
    def cfg(self) -> Config:
        try:
            return load_config(self.config_path)
        except ValueError:  # the open project's folder was deleted or renamed by hand
            with self.lock:
                return projects.ensure_project(self.config_path)

    def update_config(self, changes: dict) -> Config:
        if {"project", "projects_dir", *PROJECT_DIRS} & set(changes):
            raise ApiError("Projects are switched with the project list, not in the settings.")
        with self.lock:
            cfg = apply_dict(self.cfg(), changes, "settings")
            save_config(cfg, self.config_path)
            return cfg

    # ---------------------------------------------------------- projects
    def change_project(self, action: str, name: str) -> None:
        """Open, create or rename a project. Not while a job is writing into the open one."""
        if self.job and self.job.running:
            raise ApiError(f"'{self.job.name}' is still running. Stop it first or wait.", 409)
        act = {"open": projects.select_project, "new": projects.create_project, "rename": projects.rename_project}.get(action)
        if act is None:
            raise ApiError("Not found.", 404)
        with self.lock:
            act(self.config_path, name)
            self.job = None  # the log of the last job belongs to the project just left

    # ------------------------------------------------------------- state
    def state(self) -> dict:
        cfg = self.cfg()
        files = []
        if cfg.input_dir.is_dir():
            for p in sorted(cfg.input_dir.iterdir(), key=lambda p: natural_key(p.name)):
                ext = p.suffix.lower()
                kind = ("book" if ext in BOOK_EXTS else "image" if ext in IMAGE_EXTS
                        else "script" if ext in SCRIPT_EXTS else "folder" if p.is_dir() else None)
                if kind:
                    files.append({"name": p.name, "kind": kind, "size": p.stat().st_size if p.is_file() else 0})
        movie = cfg.output_dir / "rough_cut.mp4"
        return {
            "config": to_dict(cfg),
            "defaults": to_dict(Config()),
            "files": files,
            "workflows": self.workflows(cfg),
            "voice_clips": {name: self._file_info(cfg, Path(clip)) for name, clip in cfg.voices.items()},
            "reference_files": {name: self._file_info(cfg, Path(picture)) for name, picture in cfg.references.items()},
            "has_shots": cfg.shot_list_path.exists(),
            "movie": self._file_info(cfg, movie),
            "edl": self._file_info(cfg, movie.with_suffix(".edl")),
            "job": self.job_info(0, tail=True),
            "project": cfg.project,
            "projects": projects.list_projects(cfg),
            "project_dir": str(cfg.project_dir.resolve()),
        }

    def workflows(self, cfg: Config) -> list[dict]:
        required = required_workflows(cfg)
        out = []
        for key in WORKFLOW_KEYS:
            path = cfg.workflow_path(key)
            title, about = WORKFLOW_INFO[key]
            out.append({
                "key": key, "title": title, "about": about, "file": path.name, "exists": path.exists(),
                "required": key in required, "problems": check_workflow(cfg, key) if path.exists() else [],
                "titles_required": list(TITLES[key][0]), "titles_optional": list(TITLES[key][1]),
            })
        return out

    @staticmethod
    def _file_info(cfg: Config, path: Path) -> dict | None:
        if not path.exists():
            return None
        return {"url": "/file/" + path.as_posix(), "v": int(path.stat().st_mtime), "name": path.name}

    # ------------------------------------------------------------- input
    def save_upload(self, name: str, stream, length: int) -> str:
        name = Path(unquote(name)).name
        if not name or Path(name).suffix.lower() not in BOOK_EXTS | IMAGE_EXTS | SCRIPT_EXTS:
            raise ApiError("Use PDF, CBZ, CBR, PNG, JPG or WebP for pages and DOCX, TXT or MD for the script. An old .doc file must be re-saved as .docx in Word.")
        cfg = self.cfg()
        cfg.input_dir.mkdir(parents=True, exist_ok=True)
        tmp = cfg.input_dir / (name + ".uploading")
        with open(tmp, "wb") as f:
            while length > 0:
                chunk = stream.read(min(length, 1 << 20))
                if not chunk:
                    tmp.unlink(missing_ok=True)
                    raise ApiError("Upload was cut off.")
                f.write(chunk)
                length -= len(chunk)
        tmp.replace(cfg.input_dir / name)
        return name

    def delete_input(self, name: str) -> None:
        path = self.cfg().input_dir / Path(name).name
        if path.is_file():
            path.unlink()

    def save_voice(self, name: str, filename: str, body: bytes) -> None:
        """Store an uploaded voice clip under voices/ and point the character at it."""
        name, ext = unquote(name).strip(), Path(unquote(filename)).suffix.lower()
        if not name:
            raise ApiError("Give the character a name first.")
        if ext not in voice.VOICE_EXTS:
            raise ApiError("Use a WAV, MP3, FLAC, OGG or M4A file for the voice clip.")
        if not body:
            raise ApiError("That file is empty.")
        cfg = self.cfg()
        cfg.voices_dir.mkdir(parents=True, exist_ok=True)
        dest = cfg.voices_dir / (re.sub(r"[^A-Za-z0-9_-]", "_", name) + ext)
        tmp = dest.with_name(dest.name + ".uploading")
        tmp.write_bytes(body)
        tmp.replace(dest)
        self.update_config({"voices": {**cfg.voices, name: dest.as_posix()}})

    def delete_voice(self, name: str) -> None:
        cfg = self.cfg()
        clip = cfg.voices.get(name)
        if clip is None:
            return
        self.update_config({"voices": {k: v for k, v in cfg.voices.items() if k != name}})
        path = Path(clip).resolve()
        if path.is_file() and path.is_relative_to(cfg.voices_dir.resolve()):
            path.unlink()

    def save_reference(self, name: str, look: str, filename: str, body: bytes) -> None:
        """Store a character's reference picture (for one of their looks) and remember it in the settings."""
        cfg = self.cfg()
        name, look = refs.known(cfg, unquote(name)), unquote(look).strip()
        ext = Path(unquote(filename)).suffix.lower()
        if not name:
            raise ApiError("Add the character under “Characters and voices” first.")
        if "/" in look:
            raise ApiError("A look's name cannot contain “/”.")
        if ext not in refs.IMAGE_EXTS:
            raise ApiError("Use a PNG, JPG or WebP picture for the reference.")
        if not body:
            raise ApiError("That file is empty.")
        cfg.references_dir.mkdir(parents=True, exist_ok=True)
        dest = cfg.references_dir / (refs.file_stem(name, look) + ext)
        self._drop_reference_file(cfg, cfg.references.get(refs.key(name, look)))
        tmp = dest.with_name(dest.name + ".uploading")
        tmp.write_bytes(body)
        tmp.replace(dest)
        self.update_config({"references": {**cfg.references, refs.key(name, look): dest.as_posix()}})

    def delete_reference(self, key: str, look_too: bool) -> None:
        """Remove a reference picture; with look_too, the look itself as well."""
        cfg = self.cfg()
        changes = {"references": {k: v for k, v in cfg.references.items() if k != key}}
        if look_too:
            changes["looks"] = {k: v for k, v in cfg.looks.items() if k != key}
        self.update_config(changes)
        self._drop_reference_file(cfg, cfg.references.get(key))

    @staticmethod
    def _drop_reference_file(cfg: Config, picture: str | None) -> None:
        path = Path(picture).resolve() if picture else None
        if path and path.is_file() and path.is_relative_to(cfg.references_dir.resolve()):
            path.unlink()

    def save_workflow(self, key: str, body: bytes) -> list[str]:
        if key not in WORKFLOW_KEYS:
            raise ApiError("Unknown graph slot.")
        cfg = self.cfg()
        try:
            data = json.loads(body)
        except ValueError:
            raise ApiError("That file is not JSON. Export the graph from ComfyUI with Workflow > Export (API).")
        if isinstance(data, dict) and "nodes" in data and "links" in data:
            raise ApiError("That is a normal ComfyUI save. Use Workflow > Export (API) instead.")
        if not isinstance(data, dict) or not all(isinstance(v, dict) and "class_type" in v for v in data.values()):
            raise ApiError("That does not look like a ComfyUI API-format graph.")
        cfg.workflows_dir.mkdir(parents=True, exist_ok=True)
        cfg.workflow_path(key).write_bytes(body)
        return check_workflow(cfg, key)

    def delete_workflow(self, key: str) -> None:
        if key in WORKFLOW_KEYS:
            self.cfg().workflow_path(key).unlink(missing_ok=True)

    # ------------------------------------------------------ book preview
    def book_pages(self) -> list[dict]:
        """Thumbnails of every page of every book file, before any skipping."""
        cfg = self.cfg()
        books = []
        if not cfg.input_dir.is_dir():
            return books
        for item in sorted(cfg.input_dir.iterdir(), key=lambda p: natural_key(p.name)):
            if item.suffix.lower() not in BOOK_EXTS or not item.is_file():
                continue
            out_dir = cfg.work_dir / "00_preview" / re.sub(r"[^A-Za-z0-9._-]", "_", item.name)
            stamp = out_dir / "stamp.json"
            want = {"mtime": item.stat().st_mtime, "size": item.stat().st_size}
            try:
                info = json.loads(stamp.read_text())
            except (OSError, ValueError):
                info = {}
            if {k: info.get(k) for k in want} != want:
                out_dir.mkdir(parents=True, exist_ok=True)
                for old in out_dir.glob("*.jpg"):
                    old.unlink()
                try:
                    info = {**want, "pages": self._render_thumbs(item, out_dir), "error": ""}
                except Exception as e:
                    info = {**want, "pages": [], "error": str(e)}
                stamp.write_text(json.dumps(info))
            v = int(want["mtime"])
            books.append({
                "name": item.name, "error": info.get("error", ""),
                "pages": [{"n": n, "wide": wide, "thumb": f"/file/{(out_dir / f'{n}.jpg').as_posix()}?v={v}"}
                          for n, wide in info["pages"]],
            })
        return books

    @staticmethod
    def _render_thumbs(item: Path, out_dir: Path) -> list[list]:
        pages: list[list] = []

        def save(n: int, img) -> None:
            if img is None:
                img = np.full((THUMB_H, THUMB_H * 2 // 3, 3), 40, np.uint8)
            h, w = img.shape[:2]
            thumb = cv2.resize(img, (max(1, round(w * THUMB_H / h)), THUMB_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out_dir / f"{n}.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
            pages.append([n, bool(w > h * 1.2)])

        ext = item.suffix.lower()
        if ext == ".pdf":
            import pymupdf

            with pymupdf.open(item) as doc:
                for i, page in enumerate(doc, start=1):
                    zoom = THUMB_H / max(1.0, page.rect.height)
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                    save(i, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_GRAY2BGR))
        else:
            if ext == ".cbz":
                archive = zipfile.ZipFile(item)
            else:
                try:
                    import rarfile
                except ImportError:
                    raise RuntimeError("Reading .cbr needs `pip install rarfile` and unrar or 7z; or re-pack it as .cbz.")
                archive = rarfile.RarFile(item)
            with archive:
                names = sorted((n for n in archive.namelist() if _is_page(n)), key=natural_key)
                for i, name in enumerate(names, start=1):
                    save(i, cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR))
        return pages

    # ------------------------------------------------------------- shots
    def shots(self) -> dict:
        cfg = self.cfg()
        if not cfg.shot_list_path.exists():
            return {"shots": [], "media": {}}
        media = {}
        shots = load_shots(cfg.shot_list_path)
        for s in shots:
            panel = Path(s.get("panel_path", ""))
            line = voice.voice_path(cfg, s)
            media[s["shot_id"]] = {
                "panel": self._file_info(cfg, panel),
                "clean": self._file_info(cfg, cfg.clean_dir / f"{s['shot_id']}.png"),
                "frame": self._file_info(cfg, frame_path(cfg, s)),
                "end": self._file_info(cfg, end_frame_path(cfg, s)),
                "clip": self._file_info(cfg, final_clip(cfg, s)),
                "voice": self._file_info(cfg, line) if line else None,
                **{kind: self._file_info(cfg, p) if (p := voice.voice_path(cfg, s, kind)) else None
                   for kind in voice.VOICEOVER_KINDS},
            }
        return {"shots": shots, "media": media}

    def page_panels(self, source: str) -> dict:
        """The page a shot was cut from, with the boxes its panels were cut at."""
        cfg = self.cfg()
        from .ingest import load_page_meta
        from .plan import load_panel_fixes

        try:
            meta = next(m for m in load_page_meta(cfg.pages_dir) if m["source"] == source)
        except (OSError, ValueError, StopIteration):
            raise ApiError("That page is not in the project any more. Run 'Find panels' again.")
        page = cfg.pages_dir / meta["file"]
        img = cv2.imread(str(page))
        if img is None:
            raise ApiError("Cannot read the page picture.")
        shots = load_shots(cfg.shot_list_path) if cfg.shot_list_path.exists() else []
        return {"source": source, "image": self._file_info(cfg, page), "width": img.shape[1], "height": img.shape[0],
                "boxes": [s["box"] for s in shots if s.get("source") == source and s.get("box")],
                "by_hand": bool(load_panel_fixes(cfg).get(source))}

    def save_page_panels(self, source: str, boxes) -> None:
        """Remember hand-drawn boxes for a page (an empty list goes back to automatic). Planning applies them."""
        cfg = self.cfg()
        from .plan import load_panel_fixes, panel_fixes_path

        if not isinstance(source, str) or not source or not isinstance(boxes, list):
            raise ApiError("Bad panel boxes.")
        try:
            clean = [[int(round(float(v))) for v in b] for b in boxes]
        except (TypeError, ValueError):
            raise ApiError("Bad panel boxes.")
        if any(len(b) != 4 or b[2] < 5 or b[3] < 5 for b in clean):
            raise ApiError("Each panel needs a box with some size.")
        fixes = load_panel_fixes(cfg)
        if clean:
            fixes[source] = clean
        else:
            fixes.pop(source, None)
            # forget how the page was cut, so planning detects it again
            if cfg.shot_list_path.exists():
                shots = load_shots(cfg.shot_list_path)
                for s in shots:
                    if s.get("source") == source:
                        s.pop("box", None)
                save_shots(cfg.shot_list_path, shots)
        cfg.work_dir.mkdir(parents=True, exist_ok=True)
        panel_fixes_path(cfg).write_text(json.dumps(fixes, indent=2), encoding="utf-8")

    def save_shots(self, shots, project: str | None = None) -> None:
        if project is not None and project != self.cfg().project:
            raise ApiError("Those shots belong to another project. Nothing was saved.", 409)
        if self.job and self.job.running and self.job.name in ("plan", "run"):
            raise ApiError("Shots are being written right now. Wait for planning to finish.", 409)
        if not isinstance(shots, list) or not all(isinstance(s, dict) and s.get("shot_id") for s in shots):
            raise ApiError("Bad shot list.")
        if len({s["shot_id"] for s in shots}) != len(shots):
            raise ApiError("Two shots have the same id.")
        cfg = self.cfg()
        cfg.work_dir.mkdir(parents=True, exist_ok=True)
        save_shots(cfg.shot_list_path, shots)

    # -------------------------------------------------------------- jobs
    def start_job(self, command: str, options: dict) -> None:
        if command not in JOB_COMMANDS:
            raise ApiError("Unknown command.")
        with self.lock:
            if self.job and self.job.running:
                raise ApiError(f"'{self.job.name}' is still running. Stop it first or wait.", 409)
            argv = [sys.executable, "-u", "-m", "directorai", "--config", str(self.config_path),
                    "--project", self.cfg().project, command]
            if command == "plan":
                argv += ["--no-vlm"] * bool(options.get("no_vlm")) + ["--force"] * bool(options.get("force"))
            if command == "render" and options.get("frames_only"):
                argv.append("--frames-only")
            elif command == "render" and options.get("clean_only"):
                argv.append("--clean-only")
            if command == "render" and options.get("shots"):
                ids = [str(s) for s in options["shots"]]
                if not all(re.fullmatch(r"[\w.-]+", s) for s in ids):
                    raise ApiError("Bad shot id.")
                argv += ["--shots", *ids] + ["--redo"] * bool(options.get("redo"))
            self.job = Job(command, argv)

    def job_info(self, since: int, tail: bool = False) -> dict:
        job = self.job
        if not job:
            return {"name": None, "running": False, "returncode": None, "lines": [], "next": 0}
        n = len(job.lines)
        start = max(0, n - 200) if tail else max(0, min(since, n))
        return {"name": job.name, "running": job.running, "returncode": job.returncode,
                "lines": job.lines[start:n], "next": n}

    # ------------------------------------------------------------- files
    def resolve_file(self, rel: str) -> Path:
        cfg = self.cfg()
        path = Path(unquote(rel)).resolve()
        roots = [d.resolve() for d in (cfg.work_dir, cfg.output_dir, cfg.voices_dir, cfg.references_dir)]
        if not any(path.is_relative_to(r) for r in roots) or not path.is_file():
            raise ApiError("Not found.", 404)
        return path


def make_handler(app: App):
    page = resources.files("directorai").joinpath("gui.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        # -- helpers
        def _send(self, body: bytes, ctype: str, status: int = 200, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, status: int = 200) -> None:
            self._send(json.dumps(obj).encode(), "application/json", status)

        def _local_only(self) -> bool:
            """Refuse requests that did not come from this page (other sites, DNS rebinding)."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                return False
            origin = self.headers.get("Origin")
            return not origin or urlparse(origin).netloc == self.headers.get("Host")

        def _body(self, limit: int = 20 << 20) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length > limit:
                raise ApiError("Request too large.", 413)
            return self.rfile.read(length)

        def _serve_file(self, rel: str) -> None:
            path = app.resolve_file(rel)
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end, status = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                if start > end or start >= size:
                    return self._send(b"", ctype, 416, {"Content-Range": f"bytes */{size}"})
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(left, 1 << 18))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def _route(self, method: str) -> None:
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            path = url.path
            if method == "GET":
                if path == "/":
                    return self._send(page, "text/html; charset=utf-8")
                if path.startswith("/file/"):
                    return self._serve_file(path[len("/file/"):])
                if path == "/api/state":
                    return self._json(app.state())
                if path == "/api/checks":
                    return self._json(run_checks(app.cfg()))
                if path == "/api/book":
                    return self._json(app.book_pages())
                if path == "/api/shots":
                    return self._json(app.shots())
                if path == "/api/job":
                    return self._json(app.job_info(int(q.get("since", 0))))
                if path == "/api/panels":
                    return self._json(app.page_panels(q.get("source", "")))
            elif method == "POST":
                if path == "/api/upload":
                    name = app.save_upload(q.get("name", ""), self.rfile, int(self.headers.get("Content-Length") or 0))
                    return self._json({"name": name})
                if path == "/api/workflow":
                    return self._json({"problems": app.save_workflow(q.get("key", ""), self._body())})
                if path == "/api/voice":
                    app.save_voice(q.get("name", ""), q.get("file", ""), self._body(100 << 20))
                    return self._json({})
                if path == "/api/reference":
                    app.save_reference(q.get("name", ""), q.get("look", ""), q.get("file", ""), self._body(50 << 20))
                    return self._json({})
                data = json.loads(self._body() or b"{}")
                if path == "/api/reference/delete":
                    app.delete_reference(str(data.get("key", "")), bool(data.get("look_too")))
                    return self._json({})
                if path == "/api/config":
                    return self._json(to_dict(app.update_config(data)))
                if path == "/api/input/delete":
                    app.delete_input(str(data.get("name", "")))
                    return self._json({})
                if path == "/api/workflow/delete":
                    app.delete_workflow(str(data.get("key", "")))
                    return self._json({})
                if path == "/api/voice/delete":
                    app.delete_voice(str(data.get("name", "")))
                    return self._json({})
                if path == "/api/shots":
                    app.save_shots(data.get("shots"), data.get("project"))
                    return self._json({})
                if path == "/api/panels":
                    app.save_page_panels(data.get("source"), data.get("boxes"))
                    return self._json({})
                if path == "/api/job":
                    app.start_job(str(data.get("command", "")), data.get("options") or {})
                    return self._json({})
                if path.startswith("/api/project/"):
                    app.change_project(path.rsplit("/", 1)[1], str(data.get("name", "")))
                    return self._json({})
                if path == "/api/job/stop":
                    if app.job:
                        app.job.stop()
                    return self._json({})
            raise ApiError("Not found.", 404)

        def _handle(self, method: str) -> None:
            try:
                if not self._local_only():
                    raise ApiError("Forbidden.", 403)
                self._route(method)
            except ConnectionError:
                pass  # the browser closed the connection (a video was skipped or the page reloaded): nobody to answer
            except ApiError as e:
                self._reply_error(str(e), e.status)
            except (ValueError, comfy.ComfyError, OSError) as e:
                self._reply_error(str(e), 400)

        def _reply_error(self, message: str, status: int) -> None:
            try:
                self._json({"error": message}, status)
            except ConnectionError:
                pass

        def do_GET(self):
            self._handle("GET")

        def do_HEAD(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    return Handler


def make_server(config_path: Path | None, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(App(config_path)))
    server.daemon_threads = True
    return server


def serve(config_path: Path | None, port: int = 8600, open_browser: bool = True) -> int:
    try:
        server = make_server(config_path, port)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"error: cannot open port {port} ({e.strerror}). Try: directorai gui --port {port + 1}", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"DirectorAI is running at {url}  (projects are kept in: {Path.cwd() / 'projects'})\nPress Ctrl+C to quit.")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        server.server_close()
    return 0
