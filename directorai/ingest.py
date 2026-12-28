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


def _trim(n: int, skip_front: int, skip_back: int, name: str) -> range:
    """Indices of the story pages of an n-page book, without the cover pages."""
    if skip_front + skip_back == 0:
        return range(n)
    if n <= skip_front + skip_back:
        print(f"[ingest] {name}: only {n} pages, too few to drop covers from; keeping all of them")
        return range(n)
    parts = [f"first {skip_front}"] * bool(skip_front) + [f"last {skip_back}"] * bool(skip_back)
    print(f"[ingest] {name}: {n} pages, skipping the {' and '.join(parts)} (covers); using pages "
          f"{skip_front + 1}-{n - skip_back}")
    return range(skip_front, n - skip_back)


def extract_pages(input_dir: Path, pages_dir: Path, skip_front: int = 0, skip_back: int = 0) -> list[Path]:
    """Copy / extract every page into pages_dir as page_0001.ext, in reading order.

    skip_front / skip_back drop that many pages from the start and end of each
    whole-book file (PDF, CBZ, CBR). Loose images and folders are never trimmed.
    """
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

    def from_archive(archive, item: Path) -> None:
        names = sorted((n for n in archive.namelist() if _is_page(n)), key=natural_key)
        for i in _trim(len(names), skip_front, skip_back, item.name):
            next_path(Path(names[i]).suffix).write_bytes(archive.read(names[i]))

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
                from_archive(zf, item)
        elif ext == ".cbr":
            try:
                import rarfile
            except ImportError as e:
                raise RuntimeError(
                    f"{item.name}: reading .cbr needs `pip install rarfile` plus the "
                    "unrar or 7z program on PATH (or re-pack the archive as .cbz)."
                ) from e
            with rarfile.RarFile(item) as rf:
                from_archive(rf, item)
        elif ext == ".pdf":
            import fitz  # PyMuPDF

            with fitz.open(item) as doc:
                for i in _trim(doc.page_count, skip_front, skip_back, item.name):
                    doc[i].get_pixmap(dpi=200).save(str(next_path(".png")))

    return sorted(pages_dir.iterdir())


def read_script(input_dir: Path) -> str:
    """Concatenate every .txt/.md file in the input folder (natural order)."""
    files = sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SCRIPT_EXTS),
        key=lambda p: natural_key(p.name),
    )
    return "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files)
