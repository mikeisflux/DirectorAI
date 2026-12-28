"""Find the part of the script that belongs to a given page / panel."""

from __future__ import annotations

import re

# "PAGE 3", "## Page 3", "**PAGE THREE**" is not handled (digits only).
_PAGE_RE = re.compile(r"^[ \t]*(?:#+[ \t]*)?(?:\*\*|__)?[ \t]*PAGE[ \t]+(\d+)\b", re.IGNORECASE | re.MULTILINE)


def split_by_page(script: str) -> dict[int, str]:
    """Map page number -> script text, when the script has 'PAGE n' headings."""
    marks = list(_PAGE_RE.finditer(script))
    pages: dict[int, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(script)
        n = int(m.group(1))
        pages[n] = (pages.get(n, "") + "\n" + script[m.start():end]).strip()
    return pages


class ScriptIndex:
    def __init__(self, script: str):
        self.script = script.strip()
        self.pages = split_by_page(self.script)

    @property
    def has_page_headings(self) -> bool:
        return len(self.pages) >= 2

    def excerpt(self, page_no: int, progress: float, max_chars: int = 3500) -> str:
        """Script text for this panel.

        With 'PAGE n' headings, returns that page's section. Otherwise returns a
        window of the script centred on `progress` (0..1 through the whole comic).
        """
        if not self.script:
            return ""
        if self.has_page_headings:
            return self.pages.get(page_no, "")[:max_chars]
        if len(self.script) <= max_chars:
            return self.script
        centre = int(max(0.0, min(1.0, progress)) * len(self.script))
        start = max(0, min(len(self.script) - max_chars, centre - max_chars // 2))
        end = start + max_chars
        if start > 0:  # move forward to a line start so we do not cut a line in half
            nl = self.script.find("\n", start, end)
            start = nl + 1 if nl != -1 else start
        return self.script[start:end]
