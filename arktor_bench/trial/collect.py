"""After the agent ends: diff the workdir, copy sessions, run collect hooks, copy artifacts.

Each step is best effort. A failure is recorded and the next step still runs.
"""

from __future__ import annotations

import json
import posixpath
import shlex
from pathlib import Path, PurePosixPath

from arktor_bench.environment.container import Container
from arktor_bench.environment.docker import DockerError
from arktor_bench.models.task import TaskSpec
from arktor_bench.utils.log import trace

# Both scripts run git as root, so safe.directory admits a repo owned by another user. They write
# only under /tmp/arktor-bench: a private object store that borrows the repo's objects, and a copy
# of its index. The repo's own index, objects and HEAD are untouched.

# Prints a tree id for the workdir's repo as its files stand, tracked or not, honoring .gitignore.
# Prints nothing if there is no git repo, or no git.
_SNAPSHOT = """
set -e
git() { command git -c safe.directory='*' "$@"; }
cd "$1"
top=$(git rev-parse --show-toplevel 2>/dev/null) || exit 0
git_dir=$(git rev-parse --absolute-git-dir)
mkdir -p /tmp/arktor-bench/objects
export GIT_OBJECT_DIRECTORY=/tmp/arktor-bench/objects
export GIT_ALTERNATE_OBJECT_DIRECTORIES="$git_dir/objects"
export GIT_INDEX_FILE=/tmp/arktor-bench/index
cp "$git_dir/index" "$GIT_INDEX_FILE" 2>/dev/null || rm -f "$GIT_INDEX_FILE"
cd "$top"
git add -A
git write-tree
"""
# Prints the diff between snapshots $2 and $3.
_DIFF = """
set -e
git() { command git -c safe.directory='*' "$@"; }
cd "$1"
git_dir=$(git rev-parse --absolute-git-dir)
export GIT_OBJECT_DIRECTORY=/tmp/arktor-bench/objects
export GIT_ALTERNATE_OBJECT_DIRECTORIES="$git_dir/objects"
git diff --binary --no-color --no-ext-diff "$2" "$3"
"""


async def git_snapshot(container: Container) -> str | None:
    """The tree id of the workdir's repo as it stands, or None if it is not in a git repo."""
    return (await container.shell(_SNAPSHOT, container.workdir, timeout=600)).strip() or None


async def _diff(container: Container, base: str, dest: Path) -> list[str]:
    """agent/diff.patch: from the base snapshot to the workdir as it stands now."""
    try:
        final = await git_snapshot(container)
        if final is None:
            return ["diff: the workdir is no longer in a git repo"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        result = await container.exec(["sh", "-c", _DIFF, "sh", container.workdir, base, final],
                                      user="root", timeout=600, stdout=dest)
        result.check("git diff")
    except (DockerError, OSError) as e:
        return [f"diff: {e}"]
    return []


async def _sessions(container: Container, home: str, sessions: tuple[str, ...],
                    dest: Path) -> list[str]:
    """agent/sessions/: each session path under $HOME, if the harness left it."""
    failures: list[str] = []
    for rel in sessions:
        src = posixpath.join(home, rel)
        try:
            await container.copy_out(src, dest / rel)
        except FileNotFoundError:
            trace(f"session path {src} not found")
        except (DockerError, OSError) as e:
            failures.append(f"sessions {rel}: {e}")
    return failures


async def _hooks(container: Container, task: TaskSpec) -> list[str]:
    """The task's collect commands, in order, each with its own user and timeout."""
    failures: list[str] = []
    for i, hook in enumerate(task.verifier.collect):
        try:
            result = await container.exec(["sh", "-c", hook.command], user=hook.user,
                                          timeout=hook.timeout_sec)
        except DockerError as e:
            failures.append(f"collect hook {i}: {e}")
            continue
        trace(f"collect hook {i} {result.status}\n{result.stdout}{result.stderr}".rstrip())
        if result.exit_code != 0:
            failures.append(f"collect hook {i} {result.status}")
    return failures


def artifact_path(artifacts_dir: Path, source: str) -> Path:
    """Where an artifact is stored: its container path, under artifacts/."""
    parts = [p for p in PurePosixPath(source).parts if p not in ("/", "..")]
    return artifacts_dir.joinpath(*parts)


def artifact_archive(archives: Path, index: int) -> Path:
    """Where the tar of the task's index-th artifact is kept, if that artifact is a directory."""
    return archives / f"{index}.tar"


async def _artifacts(container: Container, task: TaskSpec, dest: Path,
                     archives: Path) -> list[str]:
    """artifacts/ and its manifest.json, if the task declares any artifacts."""
    if not task.artifacts:
        return []
    failures: list[str] = []
    manifest: list[dict[str, str]] = []
    for i, artifact in enumerate(task.artifacts):
        status = "ok"
        try:
            await container.copy_out(artifact.source, artifact_path(dest, artifact.source),
                                     exclude=artifact.exclude,
                                     archive=artifact_archive(archives, i))
        except FileNotFoundError:
            status = "missing"
        except (DockerError, OSError) as e:
            status = "failed"
            failures.append(f"artifact {artifact.source}: {e}")
        manifest.append({"source": artifact.source, "status": status})
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    trace("artifacts: " + shlex.join(f"{m['source']}={m['status']}" for m in manifest))
    return failures


async def collect(container: Container, task: TaskSpec, *, base: str | None, home: str,
                  sessions: tuple[str, ...], trial_dir: Path, archives: Path) -> list[str]:
    """Fill in agent/diff.patch, agent/sessions/ and artifacts/. Returns the steps that failed.

    The diff comes first, because a collect hook may change the repo. The tar of each directory
    artifact is kept in archives, for a separate verifier to get the artifacts back exactly.
    """
    agent_dir = trial_dir / "agent"
    failures: list[str] = []
    if base is not None:
        failures += await _diff(container, base, agent_dir / "diff.patch")
    failures += await _sessions(container, home, sessions, agent_dir / "sessions")
    failures += await _hooks(container, task)
    failures += await _artifacts(container, task, trial_dir / "artifacts", archives)
    return failures
