"""Isolate site configuration from production paths during synthetic tests."""
import os

# These assignments affect this test process and its synthetic children only.
# No test should inherit a real canonical ledger or research storage location.
for key, value in {
    'SCHEMA_STUDY_ACCOUNT': 'approved-project',
    'SCHEMA_STUDY_SITE_USER': 'researcher',
    'SCHEMA_STUDY_CONDA_ROOT': '/synthetic/conda',
    'SCHEMA_STUDY_LEDGER_PATH': '/synthetic/project-ledger.PRIVATE.json',
    'SCHEMA_STUDY_STORAGE_ROOT': '/synthetic/research-storage',
    'SCHEMA_STUDY_PROJECT_ROOT': '/synthetic/project',
    'SCHEMA_STUDY_SITE_ROOT': '/synthetic/site',
}.items():
    os.environ[key] = value
