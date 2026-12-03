"""Compatibility path; maintained implementation: schema_study.representation.representation_readiness."""
import importlib as _importlib
import sys as _sys

if __name__ == "__main__":
    import runpy as _runpy
    _runpy.run_module("schema_study.representation.representation_readiness", run_name="__main__")
else:
    _sys.modules[__name__] = _importlib.import_module("schema_study.representation.representation_readiness")
