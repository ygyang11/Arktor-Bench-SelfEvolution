from __future__ import annotations

import pytest

from arktor_bench.utils.env_vars import resolve_env_vars


def test_resolve_env_vars() -> None:
    env = {"A": "x", "EMPTY": ""}
    values = {"set": "${A}", "unset": "${B:-d}", "empty": "${EMPTY:-d}", "joined": "a:${A}",
              "nested": "${B:-${A}}", "plain": "p"}
    assert resolve_env_vars(values, env) == {"set": "x", "unset": "d", "empty": "",
                                             "joined": "a:${A}", "nested": "${A}", "plain": "p"}
    with pytest.raises(ValueError, match="B is not set"):
        resolve_env_vars({"k": "${B}"}, env)
