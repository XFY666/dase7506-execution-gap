#!/usr/bin/env python3
"""Run or inspect the separately gated executable-scratchpad experiment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ace.program_math import main


if __name__ == "__main__":
    main()
