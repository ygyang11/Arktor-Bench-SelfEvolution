from __future__ import annotations

from pathlib import Path

from arktor_bench.utils.files import script_command, tree_hash, write_atomic


def test_tree_hash_follows_paths_exec_bits_and_content(tmp_path: Path) -> None:
    (tmp_path / "Dockerfile").write_text("FROM x\n")
    (tmp_path / "run.sh").write_text("echo\n")
    first = tree_hash(tmp_path)
    assert len(first) == 12
    assert tree_hash(tmp_path) == first
    (tmp_path / "run.sh").chmod(0o755)
    assert tree_hash(tmp_path) != first


def test_write_atomic_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    write_atomic(path, "{}\n")
    write_atomic(path, '{"a": 1}\n')
    assert path.read_text() == '{"a": 1}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["run.json"]


def test_a_script_without_a_shebang_runs_with_bash(tmp_path: Path) -> None:
    (tmp_path / "solve.sh").write_text("# canary\n#!/bin/bash\nset -o pipefail\n")
    (tmp_path / "test.sh").write_text("#!/bin/sh\nexit 0\n")
    assert script_command(tmp_path / "solve.sh", "/solution/solve.sh") == [
        "bash", "/solution/solve.sh"]
    assert script_command(tmp_path / "test.sh", "/tests/test.sh") == ["/tests/test.sh"]
    assert script_command(tmp_path / "gone.sh", "/tests/gone.sh") == ["/tests/gone.sh"]
