"""Compatibility command; see historical_analysis.py."""
import runpy
from pathlib import Path
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("historical_analysis.py")), run_name="__main__")
