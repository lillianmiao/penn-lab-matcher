"""Review and verify entries in data/undergrad_status.json.

Usage:
    python -m src.scraper.verify_undergrad summary
    python -m src.scraper.verify_undergrad show ID
    python -m src.scraper.verify_undergrad mark ID [ID ...] [--value VALUE] [--unverify]
    python -m src.scraper.verify_undergrad review [--values yes no] [--all]

`review` walks through unverified entries (by default only `yes` and `no`) and asks:
    [a]ccept as is   [y]es   [l]isted-none (no_undergrads_listed)   [n]o   [u]nknown
    [s]kip   [q]uit (saves progress)
Changing the value also marks the entry verified. Changing to `no` requires evidence
already in the entry; the script refuses otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

VALUES = ("yes", "no_undergrads_listed", "no", "unknown")
DEFAULT_PATH = Path("data/undergrad_status.json")
KEYS = {"y": "yes", "l": "no_undergrads_listed", "n": "no", "u": "unknown"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def set_value(entry: dict, value: str) -> None:
    if value not in VALUES:
        raise SystemExit(f"value must be one of {', '.join(VALUES)}")
    if value == "no" and not entry.get("evidence"):
        raise SystemExit("refusing to mark 'no' without evidence (see CLAUDE.md)")
    entry["accepts_undergrads"] = value
    entry["verified"] = True


def show(fid: str, entry: dict) -> None:
    flag = "verified" if entry.get("verified") else "unverified"
    print(f"\n== {fid}: {entry['accepts_undergrads']} ({flag})")
    print(f"   group page: {entry.get('group_page_url')}")
    for ev in entry.get("evidence", []):
        quote = ev["quote"].replace("\n", "\n     | ")
        print(f"   - {ev['url']}\n     | {quote}")
    if entry.get("error"):
        print(f"   error: {entry['error']}")


def cmd_summary(data: dict) -> None:
    counts = Counter(e["accepts_undergrads"] for e in data.values())
    verified = Counter(e["accepts_undergrads"] for e in data.values() if e.get("verified"))
    print(f"{'value':<22}{'count':>6}{'verified':>10}")
    for v in VALUES:
        print(f"{v:<22}{counts[v]:>6}{verified[v]:>10}")
    print(f"{'total':<22}{sum(counts.values()):>6}{sum(verified.values()):>10}")


def cmd_review(data: dict, path: Path, values: list[str], include_verified: bool) -> None:
    todo = [
        fid for fid, e in data.items()
        if e["accepts_undergrads"] in values and (include_verified or not e.get("verified"))
    ]
    print(f"{len(todo)} entries to review")
    for n, fid in enumerate(todo, 1):
        entry = data[fid]
        show(fid, entry)
        while True:
            choice = input(f"[{n}/{len(todo)}] [a]ccept [y]es [l]isted-none [n]o [u]nknown [s]kip [q]uit: ").strip().lower()
            if choice == "a":
                entry["verified"] = True
            elif choice in KEYS:
                try:
                    set_value(entry, KEYS[choice])
                except SystemExit as exc:
                    print(exc)
                    continue
            elif choice == "s":
                pass
            elif choice == "q":
                save(path, data)
                print("saved")
                return
            else:
                continue
            break
        save(path, data)
    print("done")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, default=DEFAULT_PATH)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("summary")
    p_show = sub.add_parser("show")
    p_show.add_argument("ids", nargs="+")
    p_mark = sub.add_parser("mark")
    p_mark.add_argument("ids", nargs="+")
    p_mark.add_argument("--value", choices=VALUES)
    p_mark.add_argument("--unverify", action="store_true")
    p_review = sub.add_parser("review")
    p_review.add_argument("--values", nargs="+", choices=VALUES, default=["yes", "no"])
    p_review.add_argument("--all", action="store_true", help="include already-verified entries")
    args = parser.parse_args(argv)

    data = load(args.file)
    if args.cmd == "summary":
        cmd_summary(data)
    elif args.cmd == "show":
        for fid in args.ids:
            show(fid, data[fid])
    elif args.cmd == "mark":
        for fid in args.ids:
            if fid not in data:
                print(f"unknown id: {fid}", file=sys.stderr)
                return 1
            entry = data[fid]
            if args.unverify:
                entry["verified"] = False
            elif args.value:
                set_value(entry, args.value)
            else:
                entry["verified"] = True
            print(f"{fid}: {entry['accepts_undergrads']}, verified={entry['verified']}")
        save(args.file, data)
    elif args.cmd == "review":
        cmd_review(data, args.file, args.values, args.all)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
