#!/usr/bin/env python3
"""Run the standalone TwinRecon inference package."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


from twinrecon.cli import main as cli_main


def main():
    cli_main(root=ROOT)


if __name__ == "__main__":
    main()
