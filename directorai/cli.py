from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config


def cmd_check(cfg) -> int:
    from .checks import run_checks

    results = run_checks(cfg)
    for r in results:
        mark = "ok  " if r["ok"] else ("FAIL" if r["fatal"] else "warn")
        print(f"  [{mark}] {r['label']}" + (f": {r['detail']}" if r["detail"] else ""))
    ok = all(r["ok"] or not r["fatal"] for r in results)
    print("All good." if ok else "Fix the FAIL items above.")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="directorai", description="Comic pages + script -> rough-cut movie via ComfyUI.")
    parser.add_argument("--config", type=Path, default=None, help="path to config.toml (default: ./config.toml if present)")
    parser.add_argument("--project", default=None, metavar="NAME",
                        help="work on this project in projects/ (default: the one last opened in the app)")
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
    p.add_argument("--clean-only", action="store_true", help="only remove the word bubbles from the panels; render nothing")
    p.add_argument("--frames-only", action="store_true", help="remove the word bubbles and make the 16:9 frames; render no video")
    p.add_argument("--shots", nargs="+", metavar="SHOT_ID", help="only these shots, e.g. shot_0007")
    p.add_argument("--redo", action="store_true", help="with --shots: delete their existing frames, clips and voice lines first")

    p = sub.add_parser("assemble", help="conform clips, stitch the movie, write an EDL")
    p.add_argument("--name", default="rough_cut", help="output file name without extension")

    p = sub.add_parser("run", help="plan (if no shot list yet), render, assemble")
    p.add_argument("--name", default="rough_cut")

    p = sub.add_parser("gui", help="open the app in your browser")
    p.add_argument("--port", type=int, default=8600)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")

    args = parser.parse_args(argv)
    try:
        if args.command == "gui":
            from .gui import serve

            return serve(args.config, args.port, open_browser=not args.no_browser)
        cfg = load_config(args.config, args.project)
        if args.command == "check":
            return cmd_check(cfg)

        from .assemble import run_assemble
        from .plan import run_plan
        from .render import clip_path, end_frame_path, frame_path, run_clean, run_render, smoothed_path, upscaled_path
        from .voice import forget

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
                    end_frame_path(cfg, {"shot_id": sid}).unlink(missing_ok=True)
                    (cfg.clean_dir / f"{sid}.png").unlink(missing_ok=True)
                    clip_path(cfg, {"shot_id": sid}).unlink(missing_ok=True)
                    smoothed_path(cfg, {"shot_id": sid}).unlink(missing_ok=True)
                    upscaled_path(cfg, {"shot_id": sid}).unlink(missing_ok=True)
                    forget(cfg, sid)
            if args.clean_only or args.frames_only:
                return 1 if run_clean(cfg, only, frames=args.frames_only) else 0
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
