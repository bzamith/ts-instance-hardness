"""Where the artifacts live and the seeds of the full protocol, shared by every stage.

artifacts/seed=<s>/<dataset>/   the protocol on each real dataset and seed
artifacts/synthetic/            the controlled conditions (a separate experiment)
"""

from pathlib import Path

ROOT = Path("artifacts")
SYNTHETIC = ROOT / "synthetic"

SEEDS: tuple[int, ...] = (0, 13, 42, 121, 1050)
