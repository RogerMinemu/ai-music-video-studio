"""Parse lyrics, including Suno-style section tags: "[Chorus - bright, tender]"."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_TAG = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_FENCE = re.compile(r"```(?:\w+)?\n(.*?)```", re.S)
_CANON = {
    "intro": "intro", "verse": "verse", "pre-chorus": "pre_chorus", "prechorus": "pre_chorus",
    "chorus": "chorus", "final chorus": "chorus", "post-chorus": "post_chorus", "hook": "chorus",
    "drop": "drop", "bridge": "bridge", "build": "build", "breakdown": "breakdown", "outro": "outro",
    "instrumental": "instrumental", "interlude": "instrumental", "solo": "instrumental", "end": "end",
}


@dataclass
class Section:
    tag: str            # raw tag, e.g. "Chorus - bright, tender"
    kind: str           # canonical: verse | chorus | ...
    cue: str            # performance cue after " - "
    lines: list[str] = field(default_factory=list)


def canonical(tag: str) -> tuple[str, str]:
    name, _, cue = tag.partition(" - ")
    low = re.sub(r"\s*\d+$", "", name.strip().lower())
    for key, kind in _CANON.items():
        if low.startswith(key):
            return kind, cue.strip()
    return "other", cue.strip()


def parse(text: str) -> list[Section]:
    """Parse plain or Suno-tagged lyrics. Untagged text becomes one 'lyrics' section."""
    sections: list[Section] = []
    current: Section | None = None
    for raw in text.splitlines():
        line = raw.strip()
        m = _TAG.match(line)
        if m:
            kind, cue = canonical(m.group(1))
            current = Section(tag=m.group(1).strip(), kind=kind, cue=cue)
            sections.append(current)
            continue
        if not line or line.startswith("<!--"):
            continue
        if current is None:
            current = Section(tag="Lyrics", kind="lyrics", cue="")
            sections.append(current)
        current.lines.append(line)
    return sections


def load(path: Path) -> list[Section]:
    """Load a .txt lyrics file or a track .md (first fenced block containing section tags)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".md":
        blocks = [b for b in _FENCE.findall(text) if _TAG.search(b.splitlines()[0] if b else "") or "[" in b]
        tagged = [b for b in blocks if any(_TAG.match(ln.strip()) for ln in b.splitlines())]
        if tagged:
            text = max(tagged, key=len)
    return parse(text)


def sung_text(sections: list[Section]) -> str:
    return "\n".join(line for s in sections for line in s.lines)
