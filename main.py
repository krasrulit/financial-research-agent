"""CLI entry point: python main.py <TICKER>"""
from __future__ import annotations

import sys

from src.core.analyze import analyze


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python main.py <TICKER>   e.g. python main.py AAPL")
        sys.exit(1)
    print(analyze(sys.argv[1]))


if __name__ == "__main__":
    main()
