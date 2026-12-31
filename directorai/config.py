from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

DEFAULT_WORKFLOWS = {
    "clean": "clean.json",
    "outpaint": "outpaint.json",
    "restyle": "restyle.json",
    "wan_i2v": "wan_i2v.json",
    "wan_flf": "wan_flf2v.json",
    "ltx": "ltx_dialogue.json",
    "tts": "tts.json",
    "smooth": "smooth.json",
    "reveal": "reveal.json",
    "upscale": "upscale.json",
}
# Settings every project shares: where the tools are and which graphs to use. They live in
# config.toml. Everything else belongs to one comic and lives in that project's own file.
SHARED_KEYS = frozenset({
    "comfy_server", "ollama_url", "ollama_model", "comfy_timeout", "projects_dir", "project",
    "workflows_dir", "workflows", "min_panel_area", "panel_detector",
    "wan_fps", "wan_frame_step", "ltx_fps", "ltx_frame_step", "ltx_voice_seconds",
})
# Folders a project owns. With a project open they are always inside its folder.
PROJECT_DIRS = {"input_dir": "input", "work_dir": "work", "output_dir": "output", "voices_dir": "voices",
                "references_dir": "references"}
# settings that are tables of name = "text"
TABLES = ("characters", "voices", "looks", "references")
PROJECT_FILE = "project.toml"


@dataclass
class Config:
    comfy_server: str = "127.0.0.1:8188"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5vl:7b"

    # One folder per comic under projects_dir, each with its own input/, work/, output/ and voices/.
    # `project` names the open one; empty means the old single-project layout in this folder.
    projects_dir: Path = Path("projects")
    project: str = ""

    input_dir: Path = Path("input")
    work_dir: Path = Path("work")
    output_dir: Path = Path("output")
    workflows_dir: Path = Path("workflows")
    voices_dir: Path = Path("voices")
    references_dir: Path = Path("references")

    width: int = 1280
    height: int = 720
    fps: int = 24

    reframe: str = "outpaint"
    # "strict": the panel stays exactly as drawn in its 16:9 frame; the outpaint graph may only add
    # picture around it, and a result that redraws, moves or shrinks the panel is thrown away.
    # "loose": whatever the outpaint graph returns is used.
    frame_adherence: str = "strict"
    # a clip generated at a lower frame rate than the movie gets in-between frames when the movie is
    # built, instead of repeated ones (only when the "Smooth motion" graph did not already do it)
    smooth_low_fps: bool = True
    reading_order: str = "ltr"
    min_panel_area: float = 0.035
    panel_detector: str = "vision"  # "vision": ask the Ollama model for panel boxes; "gutters": classic detection only
    # pages dropped from the start / end of each PDF, CBZ or CBR (covers)
    skip_front_pages: int = 2
    skip_back_pages: int = 2
    # other pages to drop (ads), numbered as in the file: page 1 is the front cover
    skip_pages: list = field(default_factory=list)
    # left-hand page number of each double-page spread, same numbering
    spread_pages: list = field(default_factory=list)
    detect_spreads: bool = True

    clean_prompt: str = (
        "Remove all speech bubbles, thought bubbles, captions and sound-effect lettering. "
        "Fill in the artwork behind them. Keep everything else exactly the same."
    )

    default_duration: float = 5.0
    style_prompt: str = (
        "high-quality 2D cartoon animation, hand-drawn look, clean confident line art, "
        "rich painted shading and lighting, detailed painted backgrounds, fluid full animation, "
        "characters stay exactly on-model"
    )
    negative_prompt: str = (
        "3D render, CGI, Pixar style, photorealistic, live action, "
        "text, speech bubble, caption, watermark, comic panel border, "
        "off-model face, changing outfit, changing hairstyle, morphing features, "
        "extra limbs, deformed, blurry, static frame"
    )
    restyle_prompt: str = (
        "Redraw this image as a frame from a high-quality 2D animated cartoon: clean confident "
        "line art, rich painted shading and lighting. Keep every character's face, hair, body, "
        "outfit and colours exactly the same, and keep the composition and pose unchanged."
    )
    # name -> fixed visual description; repeated in the prompt of every shot the character is in
    characters: dict[str, str] = field(default_factory=dict)
    # name -> voice clip (audio file); every line that character speaks is read in this voice
    voices: dict[str, str] = field(default_factory=dict)
    # "Character/Look" -> what is different about that look (another outfit, a costume, ...)
    looks: dict[str, str] = field(default_factory=dict)
    # "Character" or "Character/Look" -> reference picture (turnaround sheet) of that look
    references: dict[str, str] = field(default_factory=dict)
    # whose voice clip reads captions / narration boxes (a name from [voices])
    narrator: str = "Narrator"
    # captions and thoughts as on-screen text: "auto" = only where there is no voice for them,
    # "always" = text as well as voice, "never" = voice only
    voiceover_text: str = "auto"

    wan_fps: int = 16
    wan_frame_step: int = 4
    ltx_fps: int = 24
    ltx_frame_step: int = 8
    # How much of a character's voice clip the dialogue graph is given as its voice reference. The
    # LTX ID-LoRA was trained on about 5 seconds: a longer reference makes it mumble extra words.
    # 0 sends the whole clip.
    ltx_voice_seconds: float = 5.0

    comfy_timeout: int = 3600
    workflows: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_WORKFLOWS))

    # --- derived paths -------------------------------------------------
    @property
    def pages_dir(self) -> Path:
        return self.work_dir / "01_pages"

    @property
    def panels_dir(self) -> Path:
        return self.work_dir / "02_panels"

    @property
    def clean_dir(self) -> Path:
        return self.work_dir / "02_clean"

    @property
    def frames_dir(self) -> Path:
        return self.work_dir / "03_frames"

    @property
    def clips_dir(self) -> Path:
        return self.work_dir / "04_clips"

    @property
    def upscaled_dir(self) -> Path:
        return self.work_dir / "04_upscaled"

    @property
    def smooth_dir(self) -> Path:
        return self.work_dir / "04_smooth"

    @property
    def voice_dir(self) -> Path:
        return self.work_dir / "04_voice"

    @property
    def normalized_dir(self) -> Path:
        return self.work_dir / "05_normalized"

    @property
    def shot_list_path(self) -> Path:
        return self.work_dir / "shot_list.json"

    @property
    def project_dir(self) -> Path | None:
        return self.projects_dir / self.project if self.project else None

    def workflow_path(self, key: str) -> Path:
        return self.workflows_dir / self.workflows[key]

    def validate(self) -> None:
        if self.reframe not in ("outpaint", "blur"):
            raise ValueError(f"reframe must be 'outpaint' or 'blur', got {self.reframe!r}")
        if self.reading_order not in ("ltr", "rtl"):
            raise ValueError(f"reading_order must be 'ltr' or 'rtl', got {self.reading_order!r}")
        if self.panel_detector not in ("vision", "gutters"):
            raise ValueError(f"panel_detector must be 'vision' or 'gutters', got {self.panel_detector!r}")
        if self.frame_adherence not in ("strict", "loose"):
            raise ValueError(f"frame_adherence must be 'strict' or 'loose', got {self.frame_adherence!r}")
        if self.voiceover_text not in ("auto", "always", "never"):
            raise ValueError(f"voiceover_text must be 'auto', 'always' or 'never', got {self.voiceover_text!r}")
        if self.skip_front_pages < 0 or self.skip_back_pages < 0:
            raise ValueError("skip_front_pages and skip_back_pages cannot be negative")
        from .ingest import parse_page_list, parse_spread_list

        parse_page_list(self.skip_pages, "skip_pages")
        parse_spread_list(self.spread_pages)
        if self.width % 2 or self.height % 2:
            raise ValueError("width and height must be even numbers")


def apply_dict(cfg: Config, data: dict, where: str = "config") -> Config:
    """Overlay a plain dict (parsed TOML or JSON from the GUI) onto cfg, then validate."""
    known = {f.name for f in fields(Config)}
    for key, value in data.items():
        if key not in known:
            raise ValueError(f"Unknown config key {key!r} in {where}")
        if key == "workflows":
            unknown = set(value) - set(DEFAULT_WORKFLOWS)
            if unknown:
                raise ValueError(f"Unknown workflow key(s) {sorted(unknown)} in {where}")
            cfg.workflows.update(value)
        elif key in TABLES:
            if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
                what = "path to a file" if key in ("voices", "references") else "description"
                raise ValueError(f"[{key}] in {where}: each entry must be name = \"{what}\"")
            setattr(cfg, key, dict(value))
        elif key.endswith("_dir"):
            setattr(cfg, key, Path(value))
        else:
            default = getattr(Config(), key)
            if isinstance(default, bool) != isinstance(value, bool) or not isinstance(
                    value, (int, float) if isinstance(default, float) else type(default)):
                raise ValueError(f"{key} in {where}: expected {type(default).__name__}, got {value!r}")
            setattr(cfg, key, value)
    cfg.validate()
    return cfg


def load_config(path: Path | None, project: str | None = None) -> Config:
    """Load config.toml (if present) over the defaults, then the open project's own settings.

    `project` picks a project other than the one config.toml names."""
    if path is None:
        path = Path("config.toml")
    cfg = Config()
    if Path(path).exists():
        apply_dict(cfg, tomllib.loads(Path(path).read_text(encoding="utf-8")), str(path))
    if project is not None:
        cfg.project = project
    return open_project(cfg) if cfg.project else cfg


def open_project(cfg: Config) -> Config:
    """Point cfg at its project's folders and lay that project's settings over it."""
    pdir = cfg.project_dir
    if not pdir.is_dir():
        raise ValueError(f"There is no project named {cfg.project!r} in {cfg.projects_dir}/")
    file = pdir / PROJECT_FILE
    if file.exists():
        data = tomllib.loads(file.read_text(encoding="utf-8"))
        apply_dict(cfg, {k: v for k, v in data.items() if k not in SHARED_KEYS and k not in PROJECT_DIRS}, str(file))
    for key, sub in PROJECT_DIRS.items():
        setattr(cfg, key, pdir / sub)
    return cfg


def to_dict(cfg: Config) -> dict:
    out = {}
    for f in fields(Config):
        value = getattr(cfg, f.name)
        out[f.name] = value.as_posix() if isinstance(value, Path) else value
    return out


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(str(value), ensure_ascii=False)  # a JSON string is a valid TOML basic string


def dumps_toml(cfg: Config, keys=None) -> str:
    """cfg as TOML; `keys` keeps only those settings."""
    data = {k: v for k, v in to_dict(cfg).items() if keys is None or k in keys}
    tables = {k: data.pop(k) for k in (*TABLES, "workflows") if k in data}
    lines = ["# DirectorAI settings. Saved by the app; see config.example.toml for what each key means.", ""]
    lines += [f"{key} = {_toml_value(value)}" for key, value in data.items()]
    for name, table in tables.items():
        lines += ["", f"[{name}]"] + [f"{json.dumps(k, ensure_ascii=False)} = {_toml_value(v)}" for k, v in table.items()]
    return "\n".join(lines) + "\n"


def _write(path: Path, text: str) -> None:
    tomllib.loads(text)  # never write a file we could not read back
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save_config(cfg: Config, path: Path) -> None:
    """Write the settings. With a project open, its own settings go to its project.toml and
    config.toml keeps only what every project shares."""
    cfg.validate()
    if not cfg.project:
        _write(path, dumps_toml(cfg))
        return
    everything = {f.name for f in fields(Config)}
    _write(cfg.project_dir / PROJECT_FILE, dumps_toml(cfg, everything - SHARED_KEYS - set(PROJECT_DIRS)))
    _write(path, dumps_toml(cfg, SHARED_KEYS))
