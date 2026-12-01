Implement a command-line todo manager, runnable as `python todo.py <subcommand>`:

- `add <text>` — add an item; items get a stable integer id starting at 1.
- `list` — print each item with its id and text; mark done items with `[x]`.
- `done <id>` — mark the item done (it stays in the list).
- `rm <id>` — remove the item.

Persist state as a JSON array in `./todo.json`, one object per item:
`{"id": <int>, "text": <str>, "done": <bool>}`. Exit with code 2 on invalid input
(e.g. `add` with no text, or a missing / non-integer id).
