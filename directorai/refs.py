"""Character references: a picture (turnaround sheet) of each character, and of each of their looks.

A look is the same character dressed or made up differently ("Tuxedo", "Zombie"). In the settings
a look is named "Character/Look"; the character's usual look is just "Character".

    [looks]        "Mara/Tuxedo" = "black tuxedo, hair tied back"      what is different about it
    [references]   "Mara" = ".../references/Mara.png"                  the sheet of each look
                   "Mara/Tuxedo" = ".../references/Mara__Tuxedo.png"

A shot says which look each character wears ("looks": {"Mara": "Tuxedo"}) and who comes into view
during the shot without being in the panel ("reveals": ["Dex"]).
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import Config

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def key(name: str, look: str = "") -> str:
    return f"{name}/{look}" if look else name


def split(k: str) -> tuple[str, str]:
    name, _, look = k.partition("/")
    return name.strip(), look.strip()


def file_stem(name: str, look: str = "") -> str:
    clean = lambda s: re.sub(r"[^A-Za-z0-9_-]", "_", s)
    return clean(name) + ("__" + clean(look) if look else "")


def _find(table: dict[str, str], name: str, look: str = "") -> str | None:
    want = key(name, look).lower()
    return next((v for k, v in table.items() if key(*split(k)).lower() == want), None)


def known(cfg: Config, name: str) -> str | None:
    """The character's name as written in the character list, or None."""
    return next((n for n in cfg.characters if n.lower() == str(name).strip().lower()), None)


def looks_of(cfg: Config, name: str) -> list[str]:
    """Names of the extra looks of a character, in the order they were added."""
    out: dict[str, None] = {}
    for k in list(cfg.looks) + list(cfg.references):
        n, look = split(k)
        if look and n.lower() == name.lower():
            out.setdefault(look)
    return list(out)


def look_of(cfg: Config, shot: dict, name: str) -> str:
    """The look this character wears in this shot; "" is the usual one."""
    chosen = shot.get("looks") if isinstance(shot.get("looks"), dict) else {}
    want = next((str(v).strip() for k, v in chosen.items() if str(k).lower() == name.lower()), "")
    return next((look for look in looks_of(cfg, name) if look.lower() == want.lower()), "")


def sheet(cfg: Config, name: str, look: str = "") -> Path | None:
    """The reference picture of a look; a look without its own picture uses the character's usual one."""
    for candidate in ((look, "") if look else ("",)):
        path = _find(cfg.references, name, candidate)
        if path and Path(path).is_file():
            return Path(path)
    return None


def describe(cfg: Config, shot: dict, name: str) -> str:
    """'Name: fixed traits. Name is wearing: the look.' Empty when nothing is written down for them."""
    look = look_of(cfg, shot, name)
    parts = []
    if desc := cfg.characters.get(name, "").strip():
        parts.append(f"{name}: {desc.rstrip('. ')}.")
    if look:
        outfit = (_find(cfg.looks, name, look) or "").strip() or look
        parts.append(f"{name} is wearing: {outfit.rstrip('. ')}.")
    return " ".join(parts)


def shown(cfg: Config, shot: dict) -> list[str]:
    """Known characters in the panel."""
    names = [known(cfg, c) for c in shot.get("characters") or []]
    return list(dict.fromkeys(n for n in names if n))


def reveals(cfg: Config, shot: dict) -> list[str]:
    """Known characters who are not in the panel but come into view during the shot."""
    inside = set(shown(cfg, shot))
    names = [known(cfg, c) for c in shot.get("reveals") or []] if isinstance(shot.get("reveals"), list) else []
    return list(dict.fromkeys(n for n in names if n and n not in inside))
