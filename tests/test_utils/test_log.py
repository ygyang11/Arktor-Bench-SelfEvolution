from __future__ import annotations

import asyncio
from pathlib import Path

from arktor_bench.utils.log import trace, trial_log


async def test_trace_goes_to_the_running_trial(tmp_path: Path) -> None:
    async def trial(name: str) -> asyncio.Task[None]:
        async def child() -> None:
            trace(f"{name} child")

        async def late() -> None:
            await asyncio.sleep(0.01)
            trace(f"{name} late")

        with trial_log(tmp_path / f"{name}.log"):
            trace(f"{name} start")
            await asyncio.sleep(0)             # let the other trial interleave
            await asyncio.create_task(child())
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                trace(f"{name} failed", exc_info=True)
            return asyncio.create_task(late())   # outlives the block

    trace("outside")
    leftovers = await asyncio.gather(trial("a"), trial("b"))
    await asyncio.gather(*leftovers)
    for name in ("a", "b"):
        text = (tmp_path / f"{name}.log").read_text()
        lines = [line.split(" ", 2)[2] for line in text.splitlines() if line[:2] == "20"]
        assert lines == [f"{name} start", f"{name} child", f"{name} failed"]
        assert "RuntimeError: boom" in text
