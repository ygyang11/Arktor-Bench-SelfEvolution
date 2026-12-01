"""Run tests/test.sh and read the reward it writes under /logs/verifier."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

from arktor_bench.environment.container import Container
from arktor_bench.environment.docker import DockerError, check_env
from arktor_bench.models.result import PhaseError
from arktor_bench.models.task import TaskSpec
from arktor_bench.trial.collect import artifact_archive, artifact_path
from arktor_bench.utils.env_vars import resolve_env_vars
from arktor_bench.utils.files import script_command


def _number(value: object, where: str) -> float:
    """The value as a float, if it is a finite number and not a bool."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise PhaseError("reward_invalid", f"{where} is not a finite number: {value!r}")
    return float(value)


def _json_reward(path: Path) -> float:
    try:
        rewards = json.loads(path.read_text())
    except ValueError as e:
        raise PhaseError("reward_invalid", f"reward.json: {e}") from e
    if not isinstance(rewards, dict) or not rewards:
        raise PhaseError("reward_invalid", "reward.json must be a non-empty object")
    values = {key: _number(value, f"reward.json {key!r}") for key, value in rewards.items()}
    if len(values) == 1:
        return next(iter(values.values()))
    if "reward" in values:
        return values["reward"]
    raise PhaseError("reward_ambiguous", f"reward.json keys {sorted(values)} include no 'reward'")


def _text_reward(path: Path) -> float:
    text = path.read_text(errors="replace").strip()
    try:
        value = float(text)
    except ValueError as e:
        raise PhaseError("reward_invalid", f"reward.txt is not a number: {text[:80]!r}") from e
    return _number(value, "reward.txt")


def read_reward(verifier_dir: Path) -> float:
    """reward.json wins over reward.txt. The primary reward is the only key, or else the
    "reward" key. Every value must be a finite number."""
    if (verifier_dir / "reward.json").is_file():
        return _json_reward(verifier_dir / "reward.json")
    if (verifier_dir / "reward.txt").is_file():
        return _text_reward(verifier_dir / "reward.txt")
    raise PhaseError("reward_missing", "test.sh wrote neither reward.json nor reward.txt")


async def _put_back_artifacts(container: Container, task: TaskSpec, artifacts_dir: Path,
                              archives: Path, owner: str) -> None:
    """Put each collected artifact back at its path, as the agent left it. A missing one stays
    missing. If any could not be collected, nothing is graded: the result would not be fair."""
    if not task.artifacts:
        return
    try:
        manifest = json.loads((artifacts_dir / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise PhaseError("artifact_collect_failed", f"no manifest.json: {e}") from e
    status = {entry["source"]: entry["status"] for entry in manifest}
    failed = [a.source for a in task.artifacts if status.get(a.source) not in ("ok", "missing")]
    if failed:
        raise PhaseError("artifact_collect_failed", f"not collected: {', '.join(failed)}")
    for i, artifact in enumerate(task.artifacts):
        if status[artifact.source] == "missing":
            continue
        archive = artifact_archive(archives, i)
        try:
            if archive.exists():
                await container.unpack(archive, artifact.source, owner=owner)
            else:
                await container.copy_in(artifact_path(artifacts_dir, artifact.source),
                                        artifact.source, owner=owner)
        except DockerError as e:
            raise PhaseError("artifact_upload_failed", f"{artifact.source}: {e}") from e


async def verify(container: Container, task: TaskSpec, trial_dir: Path, *, archives: Path,
                 env: Mapping[str, str], separate: bool) -> float:
    """Run test.sh and return the primary reward.

    Anything the agent left in /logs/verifier is discarded first. In shared mode the task's tests
    are copied in. A separate verifier image ships its own, and gets the collected artifacts back
    at their container paths, from the tars in archives for directories. What Bench copies in
    belongs to the verifier user.
    """
    user = task.verifier.user or container.user
    verifier_dir = trial_dir / "verifier"
    try:
        await container.shell("rm -rf /logs/verifier && mkdir -p /logs/verifier "
                              "&& chmod 777 /logs/verifier")
        if separate:
            await _put_back_artifacts(container, task, trial_dir / "artifacts", archives, user)
        else:
            await container.shell("rm -rf /tests")
            await container.copy_in(task.dir / "tests", "/tests", owner=user)
        await container.shell("chmod +x /tests/test.sh")
        test_env = {**resolve_env_vars(task.verifier.env_vars), **env}
        check_env(test_env)
    except (DockerError, ValueError) as e:
        raise PhaseError("verifier_setup_failed", str(e)) from e
    verifier_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = await container.exec(
            script_command(task.dir / "tests" / "test.sh", "/tests/test.sh"), user=user,
            env=test_env, timeout=task.verifier.timeout_sec,
            stdout=verifier_dir / "test-stdout.txt", stderr=verifier_dir / "test-stderr.txt",
        )
    except DockerError as e:
        raise PhaseError("environment_failed", str(e)) from e
    try:
        await container.copy_out("/logs/verifier", verifier_dir)
    except (DockerError, OSError) as e:
        raise PhaseError("verifier_output_failed", str(e)) from e
    if result.timed_out:
        raise PhaseError("test_timeout", f"test.sh exceeded {task.verifier.timeout_sec:g}s")
    return read_reward(verifier_dir)
