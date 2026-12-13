"""Runs the main experiment on a list of datasets, several at a time, with a live display.

Every dataset is its own process with all its seeds (they share the seed-independent measures) and
its own ``--out`` folder under ``shards/``, so no two processes write the same file; the log of each
is ``logs/<dataset>.log``. A dataset already finished in ``shards/`` is not started again, so an
interrupted run is resumed by running the same command. The processes use one thread each: the
parallelism is across datasets, not inside them. The exception is the heaviest datasets (``--solo-above``):
they run last and one at a time, with every core for the pool members, so they do not share the
machine with each other.

The bar advances by estimated cost (``(n^2 * length) ** 0.9``, the way the time of a dataset grows),
not by count: one large dataset weighs far more than a small one, and so does its share of the ETA.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from study.progress import clock
from study.settings import ROOT, SEEDS
from tsihm.data import distance_cost

BOLD, DIM, RED, GREEN = "\033[1m", "\033[2m", "\033[31m", "\033[32m"
YELLOW, CYAN, RESET = "\033[33m", "\033[36m", "\033[0m"
WIDTH = 78
WEIGHT_EXPONENT = 0.9
REQUIRED = ("oof_probabilities.npz", "measures.csv", "references.csv")
SINGLE_THREAD = ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

Command = Callable[[str], list[str]]


def weights(names: Sequence[str], inventory: Path) -> dict[str, float]:
    """Estimated relative cost of each dataset (all equal when there is no inventory)."""
    if not inventory.exists():
        return dict.fromkeys(names, 1.0)
    sizes = pd.read_csv(inventory, index_col=0)
    cost = distance_cost(sizes["n"], sizes["length"]).to_dict()
    return {name: float(cost.get(name, 1.0)) ** WEIGHT_EXPONENT for name in names}


def smallest_first(names: Sequence[str], weight: dict[str, float]) -> list[str]:
    """The cheapest datasets first, so results arrive early and the heaviest ones come last."""
    return sorted(names, key=lambda name: weight[name])


def outcome(shards: Path, name: str, seeds: Sequence[int]) -> str | None:
    """``"done"``, ``"skipped: <why>"`` or ``None`` when the dataset still has work to do."""
    folder = shards / name
    skipped = folder / "skipped.csv"
    if skipped.exists():
        reasons = pd.read_csv(skipped, index_col=0)["reason"]
        if name in reasons.index:
            return f"skipped: {reasons[name]}"
    finished = all(
        (folder / f"seed={seed}" / name / file).exists() for seed in seeds for file in REQUIRED
    )
    return "done" if finished else None


class Display:
    """The header, one line per finished dataset, and a live status line at the bottom."""

    def __init__(self, total: int, weight: dict[str, float], parallel: int) -> None:
        self.total, self.weight, self.parallel = total, weight, parallel
        self.total_weight = sum(weight.values()) or 1.0
        self.finished = self.failed = self.skipped = 0
        self.done_weight = 0.0
        self.running: dict[str, float] = {}
        self.started = time.monotonic()
        self.live = sys.stdout.isatty()
        self.lock = threading.Lock()

    def _say(self, text: str) -> None:
        if self.live:
            sys.stdout.write("\r\033[K")
        sys.stdout.write(text + "\n")

    def header(self, seeds: Sequence[int], source: Path) -> None:
        rule = "━" * WIDTH
        print(f"\n{BOLD}{CYAN}{rule}{RESET}")
        print(f"{BOLD}  Main run · {self.total} datasets, {self.parallel} at a time{RESET}")
        print(f"{BOLD}{CYAN}{rule}{RESET}")
        print(f"  {DIM}list{RESET}     {source}")
        print(f"  {DIM}seeds{RESET}    {' '.join(map(str, seeds))}")
        print(f"  {DIM}started{RESET}  {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    def start(self, name: str) -> None:
        with self.lock:
            self.running[name] = time.monotonic()
            self._status()

    def finish(self, name: str, state: str) -> None:
        with self.lock:
            took = time.monotonic() - self.running.pop(name, time.monotonic())
            self.finished += 1
            self.done_weight += self.weight[name]
            if state == "done":
                mark = f"{GREEN}✓{RESET}"
            elif state.startswith("skipped"):
                self.skipped += 1
                mark = f"{YELLOW}∙{RESET}"
            else:
                self.failed += 1
                mark = f"{RED}✗{RESET}"
            self._say(f"  {mark} {name:<30} {DIM}{clock(took):>10}  {state}{RESET}")
            self._status()

    def _status(self) -> None:
        fraction = self.done_weight / self.total_weight
        elapsed = time.monotonic() - self.started
        eta = f", ETA {clock(elapsed * (1 - fraction) / fraction)}" if fraction > 0 else ""
        filled = int(30 * fraction)
        bar = f"{CYAN}{'█' * filled}{DIM}{'░' * (30 - filled)}{RESET}"
        running = ", ".join(sorted(self.running, key=self.running.get))
        line = (
            f"[{bar}] {self.finished}/{self.total} ({fraction:.0%} of the work) "
            f"{clock(elapsed)}{eta} · {DIM}{running}{RESET}"
        )
        if self.live:
            width = shutil.get_terminal_size().columns
            sys.stdout.write("\r\033[K" + _fit(line, width))
            sys.stdout.flush()

    def summary(self, failures: dict[str, Path]) -> None:
        self._say("")
        rule = "━" * WIDTH
        print(f"{BOLD}{rule}{RESET}")
        elapsed = clock(time.monotonic() - self.started)
        print(
            f"  {GREEN}{self.finished - self.failed - self.skipped} done{RESET}, "
            f"{YELLOW}{self.skipped} skipped{RESET}, {RED}{self.failed} failed{RESET} "
            f"· {elapsed}"
        )
        for name, log in failures.items():
            print(f"  {RED}✗ {name}{RESET}  {DIM}see {log}{RESET}")
        if failures:
            print(
                f"\n{RED}{BOLD}Run it again to retry the failed ones:{RESET} finished work is kept."
            )
        elif not self.skipped:
            print(f"\n{GREEN}{BOLD}All datasets finished.{RESET}")


def _fit(text: str, width: int) -> str:
    """Cut a line with colour codes to ``width`` visible characters."""
    visible, out, i = 0, [], 0
    while i < len(text) and visible < width - 1:
        if text[i] == "\033":
            end = text.index("m", i) + 1
            out.append(text[i:end])
            i = end
            continue
        out.append(text[i])
        visible += 1
        i += 1
    return "".join(out) + RESET


def experiment_command(seeds: Sequence[int], shards: Path, max_cost: float | None) -> Command:
    def command(name: str) -> list[str]:
        args = [sys.executable, "-W", "ignore", "-m", "study.experiment"]
        args += ["--seeds", *map(str, seeds), "--datasets", name, "--out", str(shards / name)]
        return args + (["--max-cost", str(max_cost)] if max_cost else [])

    return command


def run(
    names: Sequence[str],
    parallel: int,
    command: Command,
    shards: Path,
    seeds: Sequence[int],
    logs: Path,
    inventory: Path,
    source: Path = Path("-"),
    solo_above: float | None = None,
) -> int:
    """Runs every dataset not already finished, ``parallel`` at a time; returns the failures.

    The datasets whose ``n^2 * length`` is above ``solo_above`` run afterwards, one at a time, on
    all the cores.
    """
    weight = weights(names, inventory)
    heavy = (
        {name for name in names if weight[name] > solo_above**WEIGHT_EXPONENT}
        if solo_above
        else set()
    )
    display = Display(len(names), weight, parallel)
    display.header(seeds, source)
    logs.mkdir(parents=True, exist_ok=True)
    shared = {**os.environ, **dict.fromkeys(SINGLE_THREAD, "1")}
    failures: dict[str, Path] = {}
    processes: set[subprocess.Popen] = set()

    def work(name: str) -> None:
        display.start(name)
        state = outcome(shards, name, seeds)
        if state is None:
            log = logs / f"{name}.log"
            with log.open("w") as handle:
                args, env = (
                    (command(name) + ["--jobs", "-1"], os.environ.copy())
                    if name in heavy
                    else (command(name), shared)
                )
                process = subprocess.Popen(args, stdout=handle, stderr=handle, env=env)
                processes.add(process)
                code = process.wait()
                processes.discard(process)
            state = outcome(shards, name, seeds) if code == 0 else None
            if state is None:
                failures[name] = log
                state = f"failed (exit {code})"
        display.finish(name, state)

    try:
        light = [name for name in smallest_first(names, weight) if name not in heavy]
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            list(pool.map(work, light))
        with ThreadPoolExecutor(max_workers=1) as pool:
            list(pool.map(work, smallest_first(sorted(heavy), weight)))
    except KeyboardInterrupt:
        for process in list(processes):
            process.terminate()
        print(f"\n{YELLOW}Interrupted.{RESET} Run the same command to resume.")
        return 130
    display.summary(failures)
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("list", type=Path, help="text file with one dataset name per line")
    parser.add_argument("parallel", type=int, help="how many datasets run at once")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument(
        "--max-cost", type=float, default=None, help="n^2 * length above which to skip"
    )
    parser.add_argument(
        "--solo-above",
        type=float,
        default=2e9,
        help="n^2 * length above which a dataset runs alone, last, on all cores (0: never)",
    )
    parser.add_argument("--shards", type=Path, default=Path("shards"))
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--inventory", type=Path, default=ROOT / "datasets.csv")
    args = parser.parse_args(argv)

    seeds = args.seeds or [int(s) for s in os.environ.get("SEEDS", "").split()] or list(SEEDS)
    names = [line.strip() for line in args.list.read_text().splitlines() if line.strip()]
    command = experiment_command(seeds, args.shards, args.max_cost)
    raise SystemExit(
        run(
            names,
            args.parallel,
            command,
            args.shards,
            seeds,
            args.logs,
            args.inventory,
            args.list,
            args.solo_above,
        )
    )


if __name__ == "__main__":
    main()
