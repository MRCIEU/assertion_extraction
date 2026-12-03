"""Small, allowlisted CUDA diagnostics. No model or tokenizer imports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ALLOWLIST = ('CONDA_PREFIX','CONDA_DEFAULT_ENV','CONDA_EXE','CONDA_SHLVL',
             'CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','SLURM_JOB_GPUS',
             'SLURM_STEP_GPUS','SLURM_GPUS_ON_NODE','SLURM_JOB_ID',
             'LD_LIBRARY_PATH','CUDA_HOME','CUDA_PATH','PYTHONPATH',
             'PYTHONNOUSERSITE','LOADEDMODULES','MODULEPATH')


def probe(*, tensor_test=False, torch_module=None, device_validator=None):
    started = time.perf_counter()
    result = {'python':sys.executable, 'python_realpath':str(Path(sys.executable).resolve()),
              'prefix':sys.prefix,'environment':{k:os.environ.get(k) for k in ALLOWLIST},
              'devices':[],'model_loaded':False,'tensor_test_requested':tensor_test}
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.total',
                          '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        result['nvidia_smi']={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
    except (OSError,subprocess.TimeoutExpired) as exc:
        result['nvidia_smi']={'error':str(exc)}
    try:
        if torch_module is None:
            import torch as torch_module
        t=torch_module
        result.update(torch_version=t.__version__,torch_path=t.__file__,torch_C_path=t._C.__file__,
                      cuda_build=t.version.cuda,cuda_compiled=t.cuda._is_compiled(),
                      backend_cuda_built=t.backends.cuda.is_built(),cuda_available=t.cuda.is_available())
        try:
            t.cuda.init()
            result['cuda_init']={'success':True}
        except Exception as exc:
            result['cuda_init']={'success':False,'type':type(exc).__name__,'message':str(exc)}
        result['device_count']=t.cuda.device_count()
        if result['cuda_init']['success']:
            for i in range(result['device_count']):
                with t.cuda.device(i):
                    p=t.cuda.get_device_properties(i)
                    result['devices'].append({'name':p.name,'memory_mib':p.total_memory//(1024**2),
                        'compute_capability':[p.major,p.minor],
                        'bf16_supported':p.major>=8 and t.cuda.is_bf16_supported()})
            if device_validator is not None:
                device_validator(result["devices"])
            if tensor_test:
                if result['device_count']!=1 or not result['devices'][0]['bf16_supported']:
                    raise RuntimeError('Exactly one native BF16 device required for tensor test')
                a=t.ones((32,32),device='cuda',dtype=t.bfloat16)
                c=a@a;t.cuda.synchronize()
                result['bf16_tensor']={'shape':list(c.shape),'dtype':str(c.dtype),
                                      'finite':bool(t.isfinite(c).all()),'correct':bool((c==32).all())}
                del a,c
    except Exception as exc:
        result['probe_exception']={'type':type(exc).__name__,'message':str(exc)}
    result['elapsed_seconds']=time.perf_counter()-started
    return result


def device_gate(bindings, job, env, output):
    """Persist diagnostics even on failure; full checkpoint hashing follows this gate."""
    from schema_study.execution.bp1_execution import allocation_check, require
    diagnostics=probe()
    (Path(output)/'cuda_runtime.PRIVATE.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    (Path(output)/'allocation.PRIVATE.json').write_text(json.dumps(
        {'job':job,'visible_devices':diagnostics['devices'],'diagnostics':diagnostics},indent=2)+'\n')
    require(diagnostics.get('cuda_compiled') is True, 'Loaded Torch binary has no CUDA support')
    require(diagnostics.get('cuda_init',{}).get('success') is True, 'CUDA initialisation failed; see private diagnostic')
    bindings.validate_allocation(job,env,diagnostics['devices'])


if __name__=='__main__':
    # Invoked only by the already claimed diagnostic allocation controller.
    destination=Path(sys.argv[1])
    if not os.environ.get('SLURM_JOB_ID','').isdigit():
        raise SystemExit('Slurm allocation required')
    from schema_study.execution.bp1_execution import allocation_check
    plan=json.loads(Path(sys.argv[2]).read_text());job=json.loads(Path(sys.argv[3]).read_text())
    result=probe(tensor_test=True,device_validator=lambda devices: allocation_check(plan,job,dict(os.environ),devices))
    destination.write_text(json.dumps(result,indent=2)+'\n')
