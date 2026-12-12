"""``python -m study.analysis.ablation {pool,components} [options]``: both ablations."""

from __future__ import annotations

import sys

from study.analysis.ablation import components, pool

COMMANDS = {"pool": pool.main, "components": components.main}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(
            f"usage: python -m study.analysis.ablation {{{','.join(COMMANDS)}}} [options]"
        )
    COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
