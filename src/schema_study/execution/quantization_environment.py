"""Bind the existing isolated quantization package before dependency discovery.

Transformers caches package availability at its first import. Adding a package
path afterwards is insufficient. No cache flags are patched and no package is
installed by these helpers.
"""
import importlib
import importlib.metadata
import importlib.machinery
import sys
from pathlib import Path
from schema_study.execution.resource_contract import digest, require
from schema_study.execution.bp1_execution import digest as file_hash

_ACTIVE_RECEIPT = None


def activate_bitsandbytes(receipt):
    global _ACTIVE_RECEIPT
    identity = digest(receipt)
    if _ACTIVE_RECEIPT is not None:
        require(identity == _ACTIVE_RECEIPT, 'Cannot replace the active quantization dependency')
        return
    require(receipt.get('package') == 'bitsandbytes' and receipt.get('version') == '0.48.2'
            and receipt.get('isolated_no_dependencies') is True
            and receipt.get('existing_torch_unchanged') is True, 'Unapproved isolated quantization package')
    require(not any(name in sys.modules for name in ('transformers', 'peft', 'bitsandbytes')),
            'Bind isolated bitsandbytes before importing Transformers, PEFT or bitsandbytes; restart the process')
    target = Path(receipt['target'])
    require(target.is_absolute() and target.is_dir(), 'Isolated dependency directory missing')
    files = receipt.get('files', [])
    require(files and len({x['path'] for x in files}) == len(files), 'Incomplete isolated dependency inventory')
    for item in files:
        path = Path(item['path'])
        require(path.resolve().is_relative_to(target.resolve()) and file_hash(path) == item['sha256'],
                'Isolated dependency file changed or escaped its binding')
    spec = importlib.machinery.PathFinder.find_spec('bitsandbytes', [str(target)])
    require(spec is not None and Path(spec.origin).resolve().is_relative_to(target.resolve()), 'Wrong isolated package origin')
    require(str(Path(spec.origin)) in {x['path'] for x in files}, 'Package entry point is not hash bound')
    distributions = [d for d in importlib.metadata.distributions(path=[str(target)])
                     if d.metadata['Name'].lower() == 'bitsandbytes']
    require(len(distributions) == 1 and distributions[0].version == receipt['version'], 'Isolated distribution metadata differs')
    sys.path.insert(0, str(target))
    importlib.invalidate_caches()
    require(Path(importlib.util.find_spec('bitsandbytes').origin).resolve() == Path(spec.origin).resolve(),
            'Another package shadows the bound quantization dependency')
    _ACTIVE_RECEIPT = identity


def verify_bitsandbytes_discovery(receipt):
    require(_ACTIVE_RECEIPT == digest(receipt), 'Quantization dependency has not been bound')
    from transformers.utils import is_bitsandbytes_available
    import bitsandbytes as bnb
    require(is_bitsandbytes_available(check_library_only=True), 'Transformers cannot discover the bound bitsandbytes package')
    require(bnb.__version__ == receipt['version'] and Path(bnb.__file__).resolve().is_relative_to(Path(receipt['target']).resolve()),
            'Imported quantization dependency differs')
    return {'version': bnb.__version__, 'import_path': bnb.__file__, 'transformers_library_discovery': True,
            'receipt_sha256': _ACTIVE_RECEIPT, 'bound_before_transformers_import': True}
