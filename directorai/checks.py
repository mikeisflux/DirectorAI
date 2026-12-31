"""Environment checks shared by `directorai check` and the GUI."""

from __future__ import annotations

import shutil
from pathlib import Path

import requests

from . import comfy
from .config import Config
from .render import check_workflow

WORKFLOW_KEYS = ("wan_i2v", "clean", "outpaint", "restyle", "wan_flf", "reveal", "ltx", "tts", "smooth", "upscale")


def required_workflows(cfg: Config) -> list[str]:
    return ["wan_i2v"] + (["outpaint"] if cfg.reframe == "outpaint" else [])


def run_checks(cfg: Config) -> list[dict]:
    """Each result: {ok, label, detail, fatal}. fatal=False marks optional items."""
    results: list[dict] = []

    def report(ok: bool, label: str, detail: str = "", fatal: bool = True) -> None:
        results.append({"ok": bool(ok), "label": label, "detail": "" if ok else detail, "fatal": fatal})

    for tool in ("ffmpeg", "ffprobe"):
        report(bool(shutil.which(tool)), tool, "not on PATH; install FFmpeg")

    try:
        comfy.ComfyClient(cfg.comfy_server).ping()
        report(True, f"ComfyUI at {cfg.comfy_server}")
    except Exception as e:
        report(False, f"ComfyUI at {cfg.comfy_server}", f"not reachable ({e.__class__.__name__}); is it running?")

    try:
        tags = requests.get(f"{cfg.ollama_url.rstrip('/')}/api/tags", timeout=10).json()
        names = {m["name"] for m in tags.get("models", [])}
        wanted = cfg.ollama_model if ":" in cfg.ollama_model else cfg.ollama_model + ":latest"
        report(wanted in names, f"Ollama model {cfg.ollama_model}", f"not pulled; run: ollama pull {cfg.ollama_model}")
    except Exception as e:
        report(False, f"Ollama at {cfg.ollama_url}", f"not reachable ({e.__class__.__name__}); is it running?")

    report(cfg.input_dir.is_dir(), f"input folder {cfg.input_dir}/", "missing")

    required = required_workflows(cfg)
    for key in WORKFLOW_KEYS:
        if key == "outpaint" and cfg.reframe != "outpaint":
            continue
        errs = check_workflow(cfg, key)
        optional_missing = key not in required and not cfg.workflow_path(key).exists()
        report(not errs, f"workflow {key}",
               "; ".join(errs) + (" (optional)" if optional_missing else ""), fatal=not optional_missing)
    for name, clip in cfg.voices.items():
        report(Path(clip).is_file(), f"voice clip for {name}", f"{clip} is missing", fatal=False)
    for name, picture in cfg.references.items():
        report(Path(picture).is_file(), f"reference picture for {name}", f"{picture} is missing", fatal=False)
    return results
