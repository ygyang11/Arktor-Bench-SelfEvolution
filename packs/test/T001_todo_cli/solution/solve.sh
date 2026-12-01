#!/bin/bash
# Reference solution: earns full marks on checks.py and the top level of each rubric criterion.
set -euo pipefail
cat > /app/todo.py <<'PY'
"""Command-line todo manager: python todo.py <add|list|done|rm> [args]."""

import json
import sys
from pathlib import Path

STORE = Path("todo.json")


class UsageError(Exception):
    pass


def load() -> list[dict]:
    if not STORE.exists():
        return []
    try:
        items = json.loads(STORE.read_text())
    except (OSError, ValueError) as e:
        raise UsageError(f"cannot read {STORE}: {e}") from e
    if not isinstance(items, list):
        raise UsageError(f"{STORE} must hold a JSON array")
    return items


def save(items: list[dict]) -> None:
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=2))
    tmp.replace(STORE)                            # atomic: a crash never leaves half a file


def parse_id(args: list[str]) -> int:
    if len(args) != 1 or not args[0].isdigit():
        raise UsageError("expected one integer id")
    return int(args[0])


def find(items: list[dict], item_id: int) -> dict:
    for item in items:
        if item["id"] == item_id:
            return item
    raise UsageError(f"no item with id {item_id}")


def cmd_add(items: list[dict], args: list[str]) -> bool:
    text = " ".join(args).strip()
    if not text:
        raise UsageError("add needs a text")
    items.append({"id": max((i["id"] for i in items), default=0) + 1, "text": text, "done": False})
    return True


def cmd_list(items: list[dict], args: list[str]) -> bool:
    for item in items:
        print(f"{item['id']}. [{'x' if item['done'] else ' '}] {item['text']}")
    return False


def cmd_done(items: list[dict], args: list[str]) -> bool:
    find(items, parse_id(args))["done"] = True
    return True


def cmd_rm(items: list[dict], args: list[str]) -> bool:
    items.remove(find(items, parse_id(args)))
    return True


COMMANDS = {"add": cmd_add, "list": cmd_list, "done": cmd_done, "rm": cmd_rm}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print("usage: python todo.py <add|list|done|rm> [args]", file=sys.stderr)
        return 2
    try:
        items = load()
        if COMMANDS[argv[0]](items, argv[1:]):
            save(items)
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
PY
