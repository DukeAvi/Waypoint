"""Paste generated tables and numbers into README.md and docs/*.md.

Markers (invisible when rendered):
  <!-- table:NAME -->...<!-- /table -->   replaced by results/tables/NAME.md
  <!-- n:KEY -->...<!-- /n -->            replaced by numbers.json[KEY]

Unknown names raise. Run scripts/make_tables.py first.

Usage: python scripts/update_docs.py [--check]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
TABLE_RE = re.compile(r"(<!-- table:([\w-]+) -->\n)(.*?)(<!-- /table -->)", re.S)
NUM_RE = re.compile(r"(<!-- n:([\w-]+) -->)(.*?)(<!-- /n -->)", re.S)


def render(text: str, numbers: dict[str, object]) -> str:
    def table(m: re.Match[str]) -> str:
        path = TABLES / f"{m.group(2)}.md"
        if not path.is_file():
            raise KeyError(f"no generated table {path.name}")
        return m.group(1) + path.read_text("utf-8") + m.group(4)

    def number(m: re.Match[str]) -> str:
        key = m.group(2)
        if key not in numbers:
            raise KeyError(f"no generated number {key!r}")
        return f"{m.group(1)}{numbers[key]}{m.group(4)}"

    return NUM_RE.sub(number, TABLE_RE.sub(table, text))


def main() -> int:
    check = "--check" in sys.argv
    numbers = json.loads((TABLES / "numbers.json").read_text("utf-8"))
    files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "CHANGELOG.md"]
    stale = []
    for path in files:
        if not path.is_file():
            continue
        old = path.read_text("utf-8")
        new = render(old, numbers)
        if new != old:
            stale.append(path.name)
            if not check:
                path.write_text(new, "utf-8")
    if check and stale:
        print("out of date:", ", ".join(stale))
        return 1
    print(
        ("checked" if check else "updated"),
        len(files),
        "files;",
        "changed:",
        ", ".join(stale) or "none",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
