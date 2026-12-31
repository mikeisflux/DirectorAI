"""Stage 1: pages -> panels -> shot_list.json."""

from __future__ import annotations

import json
from pathlib import Path

from . import vlm
from .config import Config
from .ingest import extract_pages, load_page_meta, read_script
from .panels import slice_page
from .script import ScriptIndex


def load_shots(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `directorai plan` first.")
    shots = json.loads(path.read_text(encoding="utf-8"))
    ids = [s.get("shot_id") for s in shots]
    if None in ids or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: every shot needs a unique 'shot_id'.")
    return shots


def save_shots(path: Path, shots: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(shots, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def panel_fixes_path(cfg: Config) -> Path:
    """Panel boxes drawn by hand in the app: {page source: [[x, y, w, h], ...]}."""
    return cfg.work_dir / "panel_fixes.json"


def load_panel_fixes(cfg: Config) -> dict[str, list[list[int]]]:
    try:
        data = json.loads(panel_fixes_path(cfg).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _carry_files(cfg: Config, kept: dict[str, str], ids: set[str]) -> None:
    """Shots are numbered in order, so adding or removing a panel renumbers the ones after it.

    kept maps old shot id -> new shot id for shots whose picture did not change: their cleaned panel,
    frame and clips follow them. Everything else made for the ids in play belonged to another picture
    and is deleted.
    """
    from .render import clip_path, end_frame_path, frame_path, smoothed_path, upscaled_path
    from .voice import forget

    def files(sid: str) -> list[Path]:
        shot = {"shot_id": sid}
        return [cfg.clean_dir / f"{sid}.png", frame_path(cfg, shot), end_frame_path(cfg, shot), clip_path(cfg, shot),
                smoothed_path(cfg, shot), upscaled_path(cfg, shot)]

    staged: list[tuple[Path, Path]] = []
    for old, new in kept.items():
        if old == new:
            continue
        for src, dst in zip(files(old), files(new)):
            if src.exists():
                tmp = src.with_name(src.name + ".moving")
                src.replace(tmp)
                staged.append((tmp, dst))
    for sid in ids:
        if kept.get(sid) != sid:
            for f in files(sid):
                f.unlink(missing_ok=True)
            forget(cfg, sid)
    for tmp, dst in staged:
        tmp.replace(dst)


def run_plan(cfg: Config, *, use_vlm: bool = True, force: bool = False) -> list[dict]:
    pages = extract_pages(cfg.input_dir, cfg.pages_dir, cfg.skip_front_pages, cfg.skip_back_pages,
                          cfg.skip_pages, cfg.spread_pages, cfg.detect_spreads)
    if not pages:
        raise RuntimeError(f"No comic pages found in {cfg.input_dir}/ (png, jpg, webp, cbz, cbr, pdf).")
    script = ScriptIndex(read_script(cfg.input_dir))
    print(f"[ingest] {len(pages)} pages; script: "
          + (f"{len(script.script)} chars, {'PAGE headings found' if script.has_page_headings else 'no PAGE headings, aligning by position'}"
             if script.script else "none found"))

    # Keep hand edits: reuse existing entries for panels we already directed.
    previous: dict[str, dict] = {}
    old_shots: list[dict] = []
    if cfg.shot_list_path.exists():
        try:
            old_shots = load_shots(cfg.shot_list_path)
        except (ValueError, KeyError, json.JSONDecodeError):
            old_shots = []
    if not force:
        # keyed by source too: skipping pages or joining spreads renumbers the panel files
        # ...and by the crop itself: a panel cut differently is a different picture
        previous = {(s["panel_path"], s.get("source"), tuple(s.get("box") or ())): s for s in old_shots}

    # Where the panels are: drawn by hand in the app, else as cut last time, else detected now.
    fixes = load_panel_fixes(cfg)
    known: dict[str, list] = {}
    if not force:
        for s in old_shots:
            if s.get("box"):
                known.setdefault(s.get("source"), []).append(tuple(s["box"]))
    before = set(cfg.panels_dir.glob("p*_panel*.png")) if cfg.panels_dir.exists() else set()
    records: list[dict] = []
    for page_no, (page, meta) in enumerate(zip(pages, load_page_meta(cfg.pages_dir)), start=1):
        # a spread is two pages of area, so a panel is a smaller fraction of it
        min_area = cfg.min_panel_area / 2 if meta["spread"] else cfg.min_panel_area
        boxes = [tuple(b) for b in fixes.get(meta["source"]) or []] or known.get(meta["source"])
        records += slice_page(page, page_no, cfg.panels_dir, min_area, cfg.reading_order == "rtl",
                              extra={"source": meta["source"], "script_pages": meta["script_pages"]},
                              vision=(cfg.ollama_url, cfg.ollama_model) if use_vlm and cfg.panel_detector == "vision" else None,
                              boxes=boxes)
    current = {Path(r["panel_path"]).resolve() for r in records}
    for stale in before:
        if stale.resolve() not in current:
            stale.unlink()
    print(f"[panels] {len(records)} panels ({sum(1 for m in load_page_meta(cfg.pages_dir) if fixes.get(m['source']))} page(s) cut by hand). "
          f"Check the numbered overlays in {cfg.panels_dir / '_debug'}/")

    shots: list[dict] = []
    kept_ids: dict[str, str] = {}
    used_on_page: list[str] = []
    vlm_down = not use_vlm
    for i, rec in enumerate(records):
        if rec["panel"] == 1:
            used_on_page = []
        shot_id = f"shot_{i + 1:04d}"
        old = previous.get((rec["panel_path"], rec["source"], tuple(rec["box"])))
        if old and not old.get("needs_review"):
            shot = {**old, **rec, "shot_id": shot_id}
            kept_ids[old["shot_id"]] = shot_id
            print(f"  {shot_id}  kept from existing shot list")
        else:
            if vlm_down:
                data = vlm.fallback_shot("no vision model used" if not use_vlm else "Ollama unreachable")
            else:
                try:
                    data = vlm.analyze_panel(
                        Path(rec["panel_path"]),
                        "\n\n".join(filter(None, dict.fromkeys(
                            # a spread's panels run across two script pages, so only single pages are narrowed
                            script.excerpt(n, i / max(1, len(records) - 1),
                                           **({"panel": rec["panel"], "panels_on_page": rec["panels_on_page"]}
                                              if len(rec["script_pages"]) == 1 else {}))
                            for n in rec["script_pages"]))),
                        used_on_page,
                        ollama_url=cfg.ollama_url,
                        model=cfg.ollama_model,
                        characters=cfg.characters,
                        position=f"script page {'-'.join(map(str, rec['script_pages']))}"
                                 f"{' (double-page spread)' if len(rec['script_pages']) > 1 else ''}, panel {rec['panel']} of {rec['panels_on_page']}",
                    )
                except vlm.VLMError as e:
                    print(f"  ! {shot_id}: {e}")
                    data = vlm.fallback_shot(str(e))
                    if "cannot reach Ollama" in str(e):
                        vlm_down = True
                        print("  ! Ollama is not reachable; remaining shots get placeholder prompts.")
            shot = {"shot_id": shot_id, **rec, **vlm.normalize_shot(data, cfg.default_duration)}
            tag = "REVIEW" if shot.get("needs_review") else shot["workflow_type"]
            print(f"  {shot_id}  p{rec['page']}/{rec['panel']}  {tag:12s} {shot['motion_prompt'][:70]}")
        used_on_page += [shot[k] for k in ("dialogue_line", "narration", "thought") if shot.get(k)]
        shots.append(shot)
        if i % 10 == 9:
            cfg.work_dir.mkdir(parents=True, exist_ok=True)
            save_shots(cfg.shot_list_path, shots)

    if shots:
        shots[-1]["bridge_with_next"] = False
    _carry_files(cfg, kept_ids, {s["shot_id"] for s in old_shots} | {s["shot_id"] for s in shots})
    save_shots(cfg.shot_list_path, shots)
    n_review = sum(1 for s in shots if s.get("needs_review"))
    est = sum(s["duration_s"] for s in shots)
    print(f"[plan] {len(shots)} shots (~{est / 60:.1f} min of footage) -> {cfg.shot_list_path}")
    if n_review:
        print(f"[plan] {n_review} shots are marked needs_review: edit their prompts, or fix the cause and re-run plan.")
    return shots
