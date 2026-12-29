from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import requests

from .config import load_config


def cmd_check(cfg) -> int:
    from . import comfy
    from .render import check_workflow

    ok = True

    def report(good: bool, label: str, detail: str = "", fatal: bool = True) -> None:
        nonlocal ok
        mark = "ok  " if good else ("FAIL" if fatal else "warn")
        print(f"  [{mark}] {label}" + (f": {detail}" if detail else ""))
        if not good and fatal:
            ok = False

    for tool in ("ffmpeg", "ffprobe"):
        report(bool(shutil.which(tool)), tool, "" if shutil.which(tool) else "not on PATH")

    try:
        comfy.ComfyClient(cfg.comfy_server).ping()
        report(True, f"ComfyUI at {cfg.comfy_server}")
    except Exception as e:
        report(False, f"ComfyUI at {cfg.comfy_server}", f"not reachable ({e.__class__.__name__})")

    try:
        tags = requests.get(f"{cfg.ollama_url.rstrip('/')}/api/tags", timeout=10).json()
        names = {m["name"] for m in tags.get("models", [])}
        wanted = cfg.ollama_model if ":" in cfg.ollama_model else cfg.ollama_model + ":latest"
        report(wanted in names, f"Ollama model {cfg.ollama_model}",
               "" if wanted in names else f"not pulled; run: ollama pull {cfg.ollama_model}")
    except Exception as e:
        report(False, f"Ollama at {cfg.ollama_url}", f"not reachable ({e.__class__.__name__})")

    report(cfg.input_dir.is_dir(), f"input folder {cfg.input_dir}/", "" if cfg.input_dir.is_dir() else "missing")

    required = ["wan_i2v"] + (["outpaint"] if cfg.reframe == "outpaint" else [])
    for key in ("clean", "outpaint", "restyle", "wan_i2v", "wan_flf", "ltx"):
        if key == "outpaint" and cfg.reframe != "outpaint":
            continue
        errs = check_workflow(cfg, key)
        optional_missing = key not in required and not cfg.workflow_path(key).exists()
        report(not errs, f"workflow {key}",
               "; ".join(errs) + (" (optional)" if optional_missing else ""), fatal=not optional_missing)
    print("All good." if ok else "Fix the FAIL items above.")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="directorai", description="Comic pages + script -> rough-cut movie via ComfyUI.")
    parser.add_argument("--config", type=Path, default=None, help="path to config.toml (default: ./config.toml if present)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="verify ffmpeg, ComfyUI, Ollama and the workflow files")

    p = sub.add_parser("plan", help="extract panels and write work/shot_list.json")
    p.add_argument("--no-vlm", action="store_true", help="skip the vision model; write placeholder prompts to edit by hand")
    p.add_argument("--force", action="store_true", help="re-direct every panel, discarding the existing shot list")

    p.add_argument("--skip-front", type=int, metavar="N", help="pages to drop from the start of each PDF/CBZ/CBR (default: config, 2)")
    p.add_argument("--skip-back", type=int, metavar="N", help="pages to drop from the end of each PDF/CBZ/CBR (default: config, 2)")

    p.add_argument("--skip-pages", nargs="+", metavar="PAGES", help="other pages to drop, e.g. 12 13 27-28 (numbered as in the file)")
    p.add_argument("--spreads", nargs="+", metavar="PAGE", help="left-hand page of each double-page spread, e.g. 8 20 (numbered as in the file)")
    p.add_argument("--no-detect-spreads", action="store_true", help="do not auto-join facing pages whose art runs across the fold")

    p = sub.add_parser("render", help="render frames and clips for every shot that has none yet")
    p.add_argument("--shots", nargs="+", metavar="SHOT_ID", help="only these shots, e.g. shot_0007")
    p.add_argument("--redo", action="store_true", help="with --shots: delete their existing frames/clips first")

    p = sub.add_parser("assemble", help="conform clips, stitch the movie, write an EDL")
    p.add_argument("--name", default="rough_cut", help="output file name without extension")

    p = sub.add_parser("run", help="plan (if no shot list yet), render, assemble")
    p.add_argument("--name", default="rough_cut")

    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command == "check":
            return cmd_check(cfg)

        from .assemble import run_assemble
        from .plan import run_plan
        from .render import clip_path, frame_path, run_render

        if args.command == "plan":
            if args.skip_front is not None:
                cfg.skip_front_pages = args.skip_front
            if args.skip_back is not None:
                cfg.skip_back_pages = args.skip_back
            if args.skip_pages is not None:
                cfg.skip_pages = args.skip_pages
            if args.spreads is not None:
                cfg.spread_pages = args.spreads
            if args.no_detect_spreads:
                cfg.detect_spreads = False
            cfg.validate()
            run_plan(cfg, use_vlm=not args.no_vlm, force=args.force)
        elif args.command == "render":
            only = set(args.shots) if args.shots else None
            if args.redo:
                if not only:
                    parser.error("--redo needs --shots")
                for sid in only:
                    frame_path(cfg, {"shot_id": sid}).unlink(missing_ok=True)
                    (cfg.clean_dir / f"{sid}.png").unlink(missing_ok=True)
                    clip_path(cfg, {"shot_id": sid}).unlink(missing_ok=True)
            return 1 if run_render(cfg, only) else 0
        elif args.command == "assemble":
            run_assemble(cfg, args.name)
        elif args.command == "run":
            if not cfg.shot_list_path.exists():
                run_plan(cfg)
            failed = run_render(cfg)
            run_assemble(cfg, args.name)
            return 1 if failed else 0
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted; finished shots are kept, re-run to continue.", file=sys.stderr)
        return 130
    return 0
