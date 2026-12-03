"""Read-only binding of the independently accepted hf-hpc/PEFT identity."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys

from schema_study.execution.bp1_execution import digest as file_sha, require
from schema_study.execution.resource_contract import digest

MODULES = {'PyYAML':'yaml','huggingface-hub':'huggingface_hub','Jinja2':'jinja2','typing-extensions':'typing_extensions'}


def bound_core(environment):
    ref=environment['scientific_identity']
    require(file_sha(Path(ref['path']))==ref['sha256'],'Scientific identity file changed')
    document=json.loads(Path(ref['path']).read_text());core=document['identity']
    require(digest(core)==document['identity_sha256']==environment['scientific_identity_sha256'],
            'Scientific environment identity changed')
    require(core['format']=='hf-hpc-scientific-identity-v1','Unknown scientific environment')
    return core


def verify_file(path,expected):
    require(Path(path).is_absolute() and file_sha(Path(path))==expected,'Environment source/binary changed')


def verify_runtime(environment):
    """Small-file/import gate before CUDA; no weights, tokenisation or CUDA init."""
    core=bound_core(environment);p=core['python']
    require(sys.executable==p['executable'] and str(Path(sys.executable).resolve())==p['realpath']
            and platform.python_version()==p['version'] and sys.prefix==p['prefix'],'Python identity mismatch')
    verify_file(sys.executable,p['sha256'])
    require(os.environ.get('PYTHONNOUSERSITE')=='1' and os.environ.get('PYTHONDONTWRITEBYTECODE')=='1','Read-only isolated Python required')
    require(os.environ.get('CONDA_PREFIX')==p['prefix'],'Explicit Conda activation absent')
    binding=core['project_binding'];helper=binding['helper'];verify_file(helper['path'],helper['sha256'])
    require(binding['expected_inventory_sha256']==core['peft']['source_inventory_sha256'],'PEFT inventory differs')
    spec=importlib.util.spec_from_file_location('_p1_verified_peft_bridge',helper['path'])
    bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
    bridge.activate(binding['expected_inventory_sha256'])
    for name,expected in core['packages'].items():
        module=importlib.import_module(MODULES.get(name,name.replace('-','_')))
        require(module.__file__==expected['import_path'] and getattr(module,'__version__',None)==expected['actual_version'],
                'Actual imported package identity differs: '+name)
        verify_file(module.__file__,expected['file_sha256'])
    peft=importlib.import_module('peft');torch=importlib.import_module('torch');t=core['torch_binary']
    require(peft.__file__==core['peft']['import_path'] and peft.__version__==core['peft']['version'],'PEFT import changed')
    require(torch.__file__==t['import_path'] and torch._C.__file__==t['extension_path']
            and torch.__version__==t['version'] and torch.version.cuda==t['cuda_build']
            and torch.cuda._is_compiled() is True and torch.backends.cuda.is_built() is True,'Actual Torch binary differs')
    verify_file(torch._C.__file__,t['extension_sha256'])
    for name,expected in core['loaded_binary_origins'].items():
        module=importlib.import_module(name)
        require(module.__file__==expected['path'],'Imported extension origin changed')
        verify_file(module.__file__,expected['sha256'])
    shared=str(Path(core['peft']['import_path']).parent.parent)
    require(shared not in sys.path,'Broad shared site-packages exposure prohibited')
    require(not any(str(getattr(m,'__file__','')).startswith(shared+'/') and n!='peft' and not n.startswith('peft.')
                    for n,m in sys.modules.copy().items()),'Unexpected shared dependency import')
    return core


def verify_large_binaries(core):
    """After the early CUDA gate, pin the exact accepted linked Torch libraries."""
    maps=Path('/proc/self/maps').read_text()
    for item in core['torch_binary']['libraries'].values():
        require(item['path'] in maps,'Accepted Torch library is not mapped')
        verify_file(item['path'],item['sha256'])
