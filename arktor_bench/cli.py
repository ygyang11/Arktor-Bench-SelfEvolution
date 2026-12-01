from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import typer

from arktor_bench.config import BENCH_HOME, get_config
from arktor_bench.datasets.loader import Dataset, load_dataset
from arktor_bench.datasets.registry import builtin_datasets
from arktor_bench.harness import create_harness
from arktor_bench.models.result import RunAborted

app = typer.Typer(no_args_is_help=True)


def _stamp() -> Path:
    return BENCH_HOME / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")


def _load(name: str) -> Dataset:
    user = {} if name in builtin_datasets() else get_config().datasets   # built-ins need no config
    try:
        return load_dataset(name, user)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e


def _run(dataset: str, harness: str, tasks: str, sample: int | None, trials: int,
         out: Path) -> Path:
    from arktor_bench.records.layout import record_run
    from arktor_bench.records.scoreboard import summary, write_scoreboard
    from arktor_bench.run.runner import run as run_trials
    names = [name.strip() for name in harness.split(",")]
    if any(not name for name in names):
        raise typer.BadParameter("harness list contains an empty name")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise typer.BadParameter(f"duplicate harness names: {duplicates}")
    cfg = get_config()  # config ValidationError is not a CLI argument error
    try:
        harnesses = {name: create_harness(name, cfg.harness) for name in names}
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    ds = _load(dataset)                                   # after the cheap checks: may download
    if ds.invalid:
        raise typer.BadParameter(f"dataset '{ds.ref}' has {len(ds.invalid)} invalid task(s); "
                                 f"see `arktor-bench validate {dataset}`")
    try:
        ts = ds.select(tasks.split(",") if tasks else None, sample)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"run: dataset={ds.ref} harness={names} tasks={len(ts)} "
               f"skipped={len(ds.skipped)} trials={trials} -> {out}")
    judge = cfg.run.judge.model if cfg.run.judge is not None else None
    try:
        record_run(out, dataset=ds.name, version=ds.version, tasks=ts, harnesses=harnesses,
                   trials=trials, judge=judge)
        asyncio.run(run_trials(ts, harnesses, trials=trials, out=out, config=cfg.run))
    except RunAborted as e:
        typer.echo(f"run: aborted: {e}", err=True)
        raise typer.Exit(1) from e
    except KeyboardInterrupt:
        typer.echo(f"run: interrupted; run again with --out {out} to resume", err=True)
        raise typer.Exit(130) from None
    typer.echo(summary(write_scoreboard(out)))
    return out


@app.command()
def run(dataset: str, harness: str, tasks: str = "", sample: int | None = None,
        trials: int = 3, out: Path | None = None) -> None:
    _run(dataset, harness, tasks, sample, trials, out or _stamp())


@app.command("import")
def import_(export: Path, out: Path | None = None) -> None:
    """Import rollouts made elsewhere, e.g. in training, as a run directory."""
    from arktor_bench.records.external import import_export
    from arktor_bench.records.scoreboard import summary, write_scoreboard
    dest = out or _stamp()
    try:
        import_export(export, dest, config=get_config())
    except (ValueError, RunAborted) as e:
        typer.echo(f"import: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"import: {export} -> {dest}")
    typer.echo(summary(write_scoreboard(dest)))


def _diagnose(runs: list[Path], harnesses: list[str], tasks: list[str],
              include_passed: bool) -> None:
    """Diagnose the runs and print the diagnosis run's summary, or exit on an error; when
    nothing is to be diagnosed, NothingToDiagnose is left to the caller."""
    from arktor_bench.diagnose.diagnose import NothingToDiagnose
    from arktor_bench.diagnose.diagnose import diagnose as diagnose_runs
    from arktor_bench.records.scoreboard import summary, write_scoreboard
    try:
        out = asyncio.run(diagnose_runs(runs, harnesses=harnesses, tasks=tasks,
                                        include_passed=include_passed, config=get_config()))
    except NothingToDiagnose:
        raise
    except (ValueError, RunAborted) as e:
        typer.echo(f"diagnose: {e}", err=True)
        raise typer.Exit(1) from e
    except KeyboardInterrupt:
        typer.echo("diagnose: interrupted; run the same command again to resume", err=True)
        raise typer.Exit(130) from None
    typer.echo(summary(write_scoreboard(out)))


@app.command()
def diagnose(runs: list[Path], harness: str = "", tasks: str = "",
             include_passed: bool = False) -> None:
    """Diagnose tasks of one or more runs into the first run's diagnosis/: by default each task
    with an execution short of full reward."""
    from arktor_bench.diagnose.diagnose import NothingToDiagnose
    try:
        _diagnose(runs, [h for h in harness.split(",") if h], [t for t in tasks.split(",") if t],
                  include_passed)
    except NothingToDiagnose as e:
        typer.echo(f"diagnose: {e}", err=True)
        raise typer.Exit(1) from e


@app.command()
def report(run: Path) -> None:
    """Induce skills from a run's diagnoses into its report/."""
    from arktor_bench.llm import FatalLLMError
    from arktor_bench.report.report import REPORT
    from arktor_bench.report.report import report as write_report
    try:
        files = asyncio.run(write_report(run, config=get_config().require_analysis()))
    except (ValueError, FatalLLMError, RuntimeError) as e:
        typer.echo(f"report: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(f"report: {len(files)} skills -> {run / REPORT}")


@app.command("eval")
def eval_(dataset: str, harness: str, tasks: str = "", sample: int | None = None,
          trials: int = 3, out: Path | None = None) -> None:
    """Run, then diagnose the run and report on it, all in one output directory; with no task
    short of full reward, stop after the run."""
    from arktor_bench.diagnose.diagnose import NothingToDiagnose
    get_config().require_analysis()               # before a run that could not be diagnosed
    run_dir = _run(dataset, harness, tasks, sample, trials, out or _stamp())
    try:
        _diagnose([run_dir], [], [], False)
    except NothingToDiagnose as e:
        typer.echo(f"eval: {e}; stopping after the run")
        return
    report(run_dir)


@app.command()
def download(dataset: str) -> None:
    """Fetch a dataset into the cache (run also fetches on first use)."""
    ds = _load(dataset)
    typer.echo(f"download: {ds.ref} -> {ds.root}  tasks={len(ds.tasks)} "
               f"skipped={len(ds.skipped)} invalid={len(ds.invalid)}")


@app.command()
def validate(dataset: str) -> None:
    """Parse every task: list the skipped (unsupported) and the invalid ones."""
    ds = _load(dataset)
    typer.echo(f"validate: {ds.ref} tasks={len(ds.tasks)} "
               f"skipped={len(ds.skipped)} invalid={len(ds.invalid)}")
    for tid, reason in sorted(ds.skipped.items()):
        typer.echo(f"SKIP {tid}: {reason}")
    for tid, err in sorted(ds.invalid.items()):
        typer.echo(f"FAIL {tid}: {err}")
    if ds.invalid:
        raise typer.Exit(1)
