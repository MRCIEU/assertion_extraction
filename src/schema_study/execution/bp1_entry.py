"""Activate a bound scientific environment before the unchanged guarded runtime."""
import os
from pathlib import Path
import sys
import json
from schema_study.execution.bp1_execution import file_checks, manifest_check, require, digest


def main():
    mode,path=sys.argv[1:];repo=Path(__file__).resolve().parents[3]
    plan=json.loads(Path(path).read_text());manifest_check(plan,execute=True)
    require(plan['mode']==mode and os.environ.get('SLURM_JOB_ID','').isdigit(),'Wrong allocation entry')
    refs=file_checks(plan,repo);environment=refs['environment']
    args=['-m','schema_study.bp1_runtime',mode,path]
    if 'scientific_identity' in environment:
        from schema_study.execution.scientific_environment import bound_core, verify_file
        core=bound_core(environment);conda=core['conda_initialisation'];verify_file(conda['path'],conda['sha256'])
        require(plan['python']==core['python']['executable'],'Bound scientific Python differs')
        for ref in environment['activation_scripts']:verify_file(ref['path'],ref['sha256'])
        os.execv('/bin/bash',['/bin/bash',str(repo/'scripts/slurm/bp1_conda_python.sh'),conda['path'],core['python']['prefix'],*args])
    os.execv(plan['python'],[plan['python'],*args])


if __name__=='__main__':main()
