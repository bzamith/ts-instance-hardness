"""Where the artifacts live::

artifacts/seed=<s>/<dataset>/   the protocol on each real dataset and seed
artifacts/synthetic/            the controlled conditions (a separate experiment)
"""

from pathlib import Path

ROOT = Path("artifacts")
SYNTHETIC = ROOT / "synthetic"
