"""Private installation paths supplied by the operator, never research identities.

Unconfigured sentinels permit model-free imports and cannot select a real site.
Set variables before importing the runtime, and bind the same values in the
approved external manifests. This does not create or migrate a resource ledger.
"""
import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[3]
STORAGE_ROOT = Path(os.environ.get('SCHEMA_STUDY_STORAGE_ROOT', '/UNCONFIGURED/research-storage'))
USER_ROOT = Path(os.environ.get('SCHEMA_STUDY_SITE_ROOT', '/UNCONFIGURED/site'))
CONDA_ROOT = Path(os.environ.get('SCHEMA_STUDY_CONDA_ROOT', '/UNCONFIGURED/conda'))
PROJECT_ROOT = Path(os.environ.get('SCHEMA_STUDY_PROJECT_ROOT', '/UNCONFIGURED/project'))
SITE_ACCOUNT = os.environ.get('SCHEMA_STUDY_ACCOUNT', 'UNCONFIGURED')
SITE_USER = os.environ.get('SCHEMA_STUDY_SITE_USER', 'UNCONFIGURED')
CANONICAL_LEDGER_PATH = os.environ.get('SCHEMA_STUDY_LEDGER_PATH', '/UNCONFIGURED/project-ledger.PRIVATE.json')


def require_configured(path):
    value = Path(path)
    if not value.is_absolute() or str(value).startswith('/UNCONFIGURED/'):
        raise ValueError('Explicit private site binding required before execution')
    return value
