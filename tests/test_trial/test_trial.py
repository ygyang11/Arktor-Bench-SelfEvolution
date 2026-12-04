from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from arktor_bench.config import HarnessInvocation
from arktor_bench.datasets.task_dir import load_task
from arktor_bench.environment.container import Container
from arktor_bench.environment.docker import DockerError, docker
from arktor_bench.harness.base import AgentCommand, AgentContext, AgentOutput, Harness
from arktor_bench.harness.nop import Nop
from arktor_bench.harness.oracle import Oracle
from arktor_bench.trajectory.atif import Agent, Trajectory
from arktor_bench.trajectory.builder import TrajectoryBuilder, usage
from arktor_bench.trial.trial import run_trial

FIXTURE = Path(__file__).parents[1] / "fixtures" / "packs" / "general" / "T001_min"
pytestmark = pytest.mark.docker


class _Shell(Harness):
    """Runs a shell script as the agent, and reports the given trajectory."""

    name = "shell"

    def __init__(self, script: str, files: dict[str, Path] | None = None,
                 trajectory: Trajectory | None = None, hosts: list[str] | None = None) -> None:
        super().__init__(HarnessInvocation(files=files or {}, allowed_hosts=hosts or []))
        self.script = script
        self.trajectory = trajectory

    def command(self, ctx: AgentContext) -> AgentCommand:
        return AgentCommand(["sh", "-c", self.script])

    def parse(self, agent_dir: Path) -> AgentOutput:
        return AgentOutput(trajectory=self.trajectory)


def _task_dir(tmp_path: Path, toml: str, dockerfile: str, test_sh: str,
              solve_sh: str = "", tests_dockerfile: str = "") -> Path:
    task = tmp_path / "task"
    shutil.copytree(FIXTURE, task)
    (task / "task.toml").write_text(toml)
    (task / "environment" / "Dockerfile").write_text(dockerfile)
    (task / "tests" / "test.sh").write_text(test_sh)
    if solve_sh:
        (task / "solution" / "solve.sh").write_text(solve_sh)
    if tests_dockerfile:
        (task / "tests" / "Dockerfile").write_text(tests_dockerfile)
    return task


async def test_oracle_trial(tmp_path: Path) -> None:
    result = await run_trial(load_task(FIXTURE), Oracle(HarnessInvocation()), tmp_path / "t",
                             agent_timeout_sec=60, verifier_env={})
    assert (result.status, result.reward) == ("completed", 1.0)
    assert json.loads((tmp_path / "t" / "result.json").read_text())["status"] == "completed"
    assert (tmp_path / "t" / "verifier" / "reward.txt").read_text().strip() == "1"
    assert not (tmp_path / "t" / "agent" / "diff.patch").exists()     # /app is not a git repo
    log = (tmp_path / "t" / "trial.log").read_text()
    for line in ("no git repo at /app: no diff", "agent ok, steps None", "phase verify",
                 "cleanup"):
        assert line in log
    assert re.search(r"sh -c <\d+-line text> sh /app", log)    # the snapshot script
    assert "__arktor_bench_pgid__" not in log


async def test_nop_trial(tmp_path: Path) -> None:
    result = await run_trial(load_task(FIXTURE), Nop(HarnessInvocation()), tmp_path / "t",
                             agent_timeout_sec=60, verifier_env={})
    assert (result.status, result.reward) == ("completed", 0.0)


async def test_diff_and_agent_planted_reward(tmp_path: Path) -> None:
    dockerfile = ("FROM python:3.12-slim\nRUN apt-get update && apt-get install -y --no-install-"
                  "recommends git && rm -rf /var/lib/apt/lists/*\nWORKDIR /app\nRUN git init -q "
                  "&& printf 'a\\n' > a.txt && printf 'x\\n' > .gitignore && git add -A && git "
                  "-c user.email=t@t -c user.name=t commit -qm init\n")
    task = _task_dir(tmp_path, 'schema_version = "1.4"\n', dockerfile,
                     "#!/bin/sh\necho 0 > /logs/verifier/reward.txt\n")
    script = ("printf 'b\\n' >> a.txt && echo new > n.txt && echo ignored > x && "
              "git -c user.email=t@t -c user.name=t commit -qam agent && "
              "mkdir -p /logs/verifier && echo 1 > /logs/verifier/planted")
    builder = TrajectoryBuilder(Agent(name="shell", version="1"))
    builder.user("edit a.txt")
    builder.agent(message="done", metrics=usage(prompt=100, completion=10, cached=60, reasoning=3))
    trajectory = builder.build()
    result = await run_trial(load_task(task), _Shell(script, trajectory=trajectory),
                             tmp_path / "t", agent_timeout_sec=60, verifier_env={})
    assert trajectory is not None and result.agent is not None
    assert result.agent.metrics == trajectory.final_metrics        # the same totals in result.json
    assert "null" not in (tmp_path / "t" / "agent" / "trajectory.json").read_text()
    patch = (tmp_path / "t" / "agent" / "diff.patch").read_text()
    assert "+b" in patch and "b/n.txt" in patch          # the agent's commit and an untracked file
    assert "b/x" not in patch                            # .gitignore is honored
    assert not (tmp_path / "t" / "verifier" / "planted").exists()
    assert (result.status, result.reward) == ("completed", 0.0)


def _separate_task(tmp_path: Path, test_sh: str) -> Path:
    toml = ('schema_version = "1.4"\nartifacts = ["/app/answer.txt", "/app/out", "/app/none"]\n'
            '[verifier]\nenvironment_mode = "separate"\n')
    return _task_dir(tmp_path, toml, "FROM python:3.12-slim\nWORKDIR /app\n", test_sh,
                     tests_dockerfile="FROM python:3.12-slim\nCOPY test.sh /tests/test.sh\n")


_MAKE_ARTIFACTS = ("echo ok > answer.txt && mkdir out && echo data > out/data.txt && "
                   "ln -s data.txt out/rel && ln -s /etc/hostname out/abs")


async def test_separate_verifier_gets_artifacts_back_as_left(tmp_path: Path) -> None:
    test_sh = ('#!/bin/bash\nif grep -qx ok /app/answer.txt && [ "$(cat /app/out/rel)" = data ] '
               '&& [ "$(readlink /app/out/abs)" = /etc/hostname ] && [ ! -e /app/none ]; '
               "then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n")
    task = _separate_task(tmp_path, test_sh)
    result = await run_trial(load_task(task), _Shell(_MAKE_ARTIFACTS), tmp_path / "t",
                             agent_timeout_sec=60, verifier_env={})
    manifest = json.loads((tmp_path / "t" / "artifacts" / "manifest.json").read_text())
    assert [m["status"] for m in manifest] == ["ok", "ok", "missing"]
    assert (result.status, result.reward) == ("completed", 1.0)
    out = tmp_path / "t" / "artifacts" / "app" / "out"
    assert (out / "rel").is_symlink() and not (out / "abs").exists()   # the host copy is safe


async def test_a_failed_artifact_copy_is_not_graded(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    copy_out = Container.copy_out

    async def failing_copy_out(self: Container, src: str, dest: Path, **kwargs: Any) -> None:
        if src == "/app/out":
            raise DockerError("injected")
        await copy_out(self, src, dest, **kwargs)

    monkeypatch.setattr(Container, "copy_out", failing_copy_out)
    task = _separate_task(tmp_path, "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    result = await run_trial(load_task(task), _Shell(_MAKE_ARTIFACTS), tmp_path / "t",
                             agent_timeout_sec=60, verifier_env={})
    assert (result.status, result.reward) == ("verifier_error", None)
    assert result.verify is not None and result.verify.error is not None
    assert result.verify.error.kind == "artifact_collect_failed"


async def test_image_user_owns_what_bench_copies_in(tmp_path: Path) -> None:
    test_sh = ("#!/bin/sh\nif [ -f /nonexistent/.tool/made ] && [ -O /tests/test.sh ]; "
               "then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n")
    task = _task_dir(tmp_path, 'schema_version = "1.4"\n',
                     "FROM python:3.12-slim\nWORKDIR /app\nUSER nobody\n", test_sh)
    (tmp_path / "token").write_text("t")
    harness = _Shell('touch "$HOME/.tool/made"', files={"~/.tool/token": tmp_path / "token"})
    result = await run_trial(load_task(task), harness, tmp_path / "t",
                             agent_timeout_sec=60, verifier_env={})
    assert (result.status, result.reward) == ("completed", 1.0)   # nobody's HOME is /nonexistent


_NO_NETWORK_AGENT = 'schema_version = "1.4"\n[agent]\nnetwork_mode = "no-network"\n'
# The verifier, on the internet again, checks what the agent saw: reward 1 if it all holds.
_CHECK = ('#!/bin/sh\nif {agent_saw} && ls /sys/class/net | grep -qx eth0; '
          "then echo 1; else echo 0; fi > /logs/verifier/reward.txt\n")


async def test_an_agent_without_network_reaches_nothing(tmp_path: Path) -> None:
    agent_saw = "! grep -qx eth0 /app/net && [ ! -s /app/proxy ]"
    task = _task_dir(tmp_path, _NO_NETWORK_AGENT, "FROM python:3.12-slim\nWORKDIR /app\n",
                     _CHECK.format(agent_saw=agent_saw))
    script = "ls /sys/class/net > /app/net; env | grep -i _proxy > /app/proxy || true"
    result = await run_trial(load_task(task), _Shell(script), tmp_path / "t",
                             agent_timeout_sec=60, verifier_env={})
    assert (result.status, result.reward) == ("completed", 1.0)
    assert "agent network: none" in (tmp_path / "t" / "trial.log").read_text()


async def test_an_agent_with_hosts_goes_through_the_proxy(tmp_path: Path) -> None:
    agent_saw = 'grep -q "^http://" /app/proxy && grep -qx 403 /app/fetch'
    task = _task_dir(tmp_path, _NO_NETWORK_AGENT, "FROM python:3.12-slim\nWORKDIR /app\n",
                     _CHECK.format(agent_saw=agent_saw))
    (tmp_path / "fetch.py").write_text(
        "import urllib.error, urllib.request\ntry:\n"
        "    urllib.request.urlopen('http://10.255.255.1:8000/', timeout=5)\n"
        "except urllib.error.HTTPError as e:\n    print(e.code)\n"
        "except OSError:\n    print('failed')\n")
    script = 'echo "$HTTPS_PROXY" > /app/proxy; python3 /tmp/fetch.py > /app/fetch'
    harness = _Shell(script, files={"/tmp/fetch.py": tmp_path / "fetch.py"},
                     hosts=["models.example.com"])
    result = await run_trial(load_task(task), harness, tmp_path / "t",
                             agent_timeout_sec=60, verifier_env={})
    assert (result.status, result.reward) == ("completed", 1.0)
    log = (tmp_path / "t" / "trial.log").read_text()
    assert "agent network: only models.example.com" in log
    assert "the proxy refused: 10.255.255.1" in log
    created = re.search(r"docker network create .* (\S+-net)$", log, re.M)
    assert created is not None
    with pytest.raises(DockerError, match="not found"):              # removed with the trial
        await docker("network", "inspect", created[1])
