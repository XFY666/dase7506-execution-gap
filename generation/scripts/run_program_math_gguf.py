#!/usr/bin/env python3
"""Entry point for the separately identified GGUF Q8_0 program-math experiment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ace.program_math_gguf import main


if __name__ == "__main__":
    main()
