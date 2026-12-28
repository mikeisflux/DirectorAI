"""Collect comic pages from loose images, CBZ, CBR and PDF into one ordered folder."""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
SCRIPT_EXTS = {".txt", ".md"}


def natural_key(name: str) -> list:
    """Sort 'page2' before 'page10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _is_page(name: str) -> bool:
    p = Path(name)
    return (
        p.suffix.lower() in IMAGE_EXTS
        and not name.startswith("__MACOSX")
        and not p.name.startswith(".")
    )


def extract_pages(input_dir: Path, pages_dir: Path) -> list[Path]:
    """Copy / extract every page into pages_dir as page_0001.ext, in reading order."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if pages_dir.exists():
        shutil.rmtree(pages_dir)
    pages_dir.mkdir(parents=True)

    counter = 0

    def next_path(ext: str) -> Path:
        nonlocal counter
        counter += 1
        return pages_dir / f"page_{counter:04d}{ext.lower()}"

    for item in sorted(input_dir.iterdir(), key=lambda p: natural_key(p.name)):
        ext = item.suffix.lower()
        if item.is_dir():
            for img in sorted(item.rglob("*"), key=lambda p: natural_key(str(p))):
                if img.is_file() and _is_page(img.name):
                    shutil.copyfile(img, next_path(img.suffix))
        elif ext in IMAGE_EXTS:
            shutil.copyfile(item, next_path(ext))
        elif ext == ".cbz":
            with zipfile.ZipFile(item) as zf:
                for name in sorted(zf.namelist(), key=natural_key):
                    if _is_page(name):
                        next_path(Path(name).suffix).write_bytes(zf.read(name))
        elif ext == ".cbr":
            try:
                import rarfile
            except ImportError as e:
                raise RuntimeError(
                    f"{item.name}: reading .cbr needs `pip install rarfile` plus the "
                    "unrar or 7z program on PATH (or re-pack the archive as .cbz)."
                ) from e
            with rarfile.RarFile(item) as rf:
                for name in sorted(rf.namelist(), key=natural_key):
                    if _is_page(name):
                        next_path(Path(name).suffix).write_bytes(rf.read(name))
        elif ext == ".pdf":
            import fitz  # PyMuPDF

            with fitz.open(item) as doc:
                for page in doc:
                    page.get_pixmap(dpi=200).save(str(next_path(".png")))

    return sorted(pages_dir.iterdir())


def read_script(input_dir: Path) -> str:
    """Concatenate every .txt/.md file in the input folder (natural order)."""
    files = sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SCRIPT_EXTS),
        key=lambda p: natural_key(p.name),
    )
    return "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files)
