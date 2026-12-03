#!/usr/bin/env python3
"""Analyse accepted results for the frozen three-approach study."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from schema_study.analysis.condition_comparisons import main

if __name__ == '__main__':
    main()
