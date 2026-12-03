"""Compatibility command; see measure_linguistic_certainty.py."""
import runpy
from pathlib import Path
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("measure_linguistic_certainty.py")), run_name="__main__")
