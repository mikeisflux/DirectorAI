"""Projects: one folder per comic, each with its own input/, work/, output/, voices/ and settings.

    projects/
      my_comic/
        project.toml     settings of this comic (pages to skip, look, characters, voices)
        input/           the comic and its script
        references/      character sheets
        work/            01_pages, 02_panels ... and shot_list.json
        output/          the finished movie
        voices/          voice clips of its characters

config.toml next to it keeps what every project shares (ComfyUI, Ollama, the graphs) and
remembers which project is open.
"""

from __future__ import annotations

import json
import re
import shutil
import tomllib
from pathlib import Path

from .config import PROJECT_DIRS, Config, apply_dict, load_config, save_config

# Settings a new project does not take over from the one that was open: they describe one book.
PER_BOOK = ("characters", "voices", "looks", "references", "skip_front_pages", "skip_back_pages", "skip_pages", "spread_pages")
BOOK_EXTS = (".pdf", ".cbz", ".cbr")


def clean_name(name: str) -> str:
    """A project name that is safe as a folder name on every system and in every tool we call."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip()).strip("_")[:60]
    if not name:
        raise ValueError("Give the project a name made of letters and numbers.")
    return name


def list_projects(cfg: Config) -> list[str]:
    if not cfg.projects_dir.is_dir():
        return []
    return sorted((p.name for p in cfg.projects_dir.iterdir() if p.is_dir()), key=str.lower)


def _shared(config_path: Path) -> Config:
    """config.toml alone, without opening any project."""
    cfg = Config()
    if config_path.exists():
        apply_dict(cfg, tomllib.loads(config_path.read_text(encoding="utf-8")), str(config_path))
    return cfg


def _taken(cfg: Config, name: str) -> bool:
    return name.lower() in (p.lower() for p in list_projects(cfg))


def create_project(config_path: Path, name: str) -> Config:
    """Make an empty project and open it. It starts with the look of the project that was open."""
    name = clean_name(name)
    shared = _shared(config_path)
    if _taken(shared, name):
        raise ValueError(f"There is already a project named {name!r}.")
    try:
        cfg = load_config(config_path)
    except ValueError:  # the open project's folder is gone
        cfg = shared
    fresh = Config()
    for key in PER_BOOK:
        setattr(cfg, key, getattr(fresh, key))
    cfg.project = name
    for sub in PROJECT_DIRS.values():
        (cfg.project_dir / sub).mkdir(parents=True)
    for key, sub in PROJECT_DIRS.items():
        setattr(cfg, key, cfg.project_dir / sub)
    save_config(cfg, config_path)
    return cfg


def select_project(config_path: Path, name: str) -> Config:
    shared = _shared(config_path)
    if name not in list_projects(shared):
        raise ValueError(f"There is no project named {name!r}.")
    cfg = load_config(config_path, project=name)
    save_config(cfg, config_path)
    return cfg


def rename_project(config_path: Path, new: str) -> Config:
    """Rename the open project: its folder, and every path into it that the project remembers."""
    new = clean_name(new)
    cfg = load_config(config_path)
    old_dir = cfg.project_dir
    if old_dir is None:
        raise ValueError("No project is open.")
    if new == cfg.project:
        return cfg
    if _taken(cfg, new) and new.lower() != cfg.project.lower():
        raise ValueError(f"There is already a project named {new!r}.")
    new_dir = cfg.projects_dir / new
    try:
        old_dir.rename(new_dir)
    except OSError as e:
        raise ValueError(f"Could not rename the project folder ({e.strerror}). Close any program that has a file from it open.")
    moved = {old_dir / sub: new_dir / sub for sub in PROJECT_DIRS.values()}
    cfg.voices = {k: _moved(v, moved) for k, v in cfg.voices.items()}
    cfg.references = {k: _moved(v, moved) for k, v in cfg.references.items()}
    cfg.project = new
    for key, sub in PROJECT_DIRS.items():
        setattr(cfg, key, new_dir / sub)
    _repoint(cfg, moved)
    save_config(cfg, config_path)
    return cfg


def ensure_project(config_path: Path) -> Config:
    """Make sure a project is open, and return its settings.

    A folder still in the old single-project layout (input/, work/, output/ and voices/ next to
    config.toml) has those folders moved into a project of its own, with nothing left behind."""
    shared = _shared(config_path)
    names = list_projects(shared)
    if shared.project in names:
        return load_config(config_path)
    if names:
        return select_project(config_path, names[0])
    return _adopt(shared, config_path)


def _adopt(cfg: Config, config_path: Path) -> Config:
    """Turn the old layout into the first project."""
    old = {key: getattr(cfg, key) for key in PROJECT_DIRS}
    books = sorted(p for p in old["input_dir"].iterdir() if p.suffix.lower() in BOOK_EXTS) if old["input_dir"].is_dir() else []
    try:
        name = clean_name(books[0].stem if books else "")
    except ValueError:
        name = "my_first_project"
    cfg.project = name
    pdir = cfg.project_dir
    pdir.mkdir(parents=True)
    moved: dict[Path, Path] = {}
    try:
        for key, sub in PROJECT_DIRS.items():
            if old[key].is_dir():
                shutil.move(str(old[key]), str(pdir / sub))
                moved[old[key]] = pdir / sub
    except OSError as e:
        for src, dest in moved.items():  # all or nothing: put back what was already moved
            shutil.move(str(dest), str(src))
        shutil.rmtree(pdir, ignore_errors=True)
        raise RuntimeError(f"Could not move {old[key]}/ into the new project folder {pdir}/ ({e.strerror or e}). "
                           "Close any program that has a file from it open, then start DirectorAI again.") from e
    for key, sub in PROJECT_DIRS.items():
        (pdir / sub).mkdir(exist_ok=True)
        setattr(cfg, key, pdir / sub)
    cfg.voices = {k: _moved(v, moved) for k, v in cfg.voices.items()}
    cfg.references = {k: _moved(v, moved) for k, v in cfg.references.items()}
    _repoint(cfg, moved)
    save_config(cfg, config_path)
    print(f"[projects] moved this folder's comic into its own project: {pdir}/")
    return cfg


def _moved(path: str, moved: dict[Path, Path]) -> str:
    """Where a remembered file path points now that its folder has moved."""
    text = Path(path).as_posix()
    for src, dest in moved.items():
        prefix = src.as_posix().rstrip("/") + "/"
        if text.startswith(prefix):
            return dest.as_posix() + "/" + text[len(prefix):]
    return path


def _repoint(cfg: Config, moved: dict[Path, Path]) -> None:
    """Fix the file paths written inside the project's own files after its folders moved."""
    if cfg.shot_list_path.exists():
        shots = json.loads(cfg.shot_list_path.read_text(encoding="utf-8"))
        for s in shots:
            if s.get("panel_path"):
                s["panel_path"] = _moved(s["panel_path"], moved)
        cfg.shot_list_path.write_text(json.dumps(shots, indent=2, ensure_ascii=False), encoding="utf-8")
    if cfg.voice_dir.is_dir():  # each spoken line remembers which voice clip it was read in
        for meta in cfg.voice_dir.glob("*.json"):
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if isinstance(data, dict) and isinstance(data.get("sample"), str):
                data["sample"] = _moved(data["sample"], moved)
                meta.write_text(json.dumps(data), encoding="utf-8")
