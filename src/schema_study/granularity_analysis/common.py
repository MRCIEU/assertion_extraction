"""BP1 read-only inputs. All new artefacts stay below the analysis directory."""
import json, gzip, hashlib, os, subprocess
from pathlib import Path
from schema_study.execution.experiment_governance import read_bound, file_hash

D = Path.cwd()
B = D.parent
A = B/'experimental_development_20261216'
F = B/'preparation/formal_three_groups_20261203'
H = B/'preparation/model_validation_recovery_20261204'
REPO = Path(__file__).resolve().parents[3]
BASE = json.loads((REPO/'configs/granularity_analysis/design.json').read_text())
LEVELS = ['P0','P1','P2','P3']


def load(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    f = D/path
    dest = f.with_suffix('.tmp')
    dest.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    dest.replace(f)


def line_records(ref):
    assert file_hash(ref['path']) == ref['sha256']
    with gzip.open(ref['path'], 'rt') as handle:
        yield from map(json.loads, handle)


def inputs():
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:
        raise RuntimeError('A CPU compute allocation is required')
    resume = load(A/'RESUME.PRIVATE.json')
    assert resume['commit']==BASE['baseline']
    registry = read_bound(resume['registry'])
    plan = read_bound(registry['formal-v2.C.E5.P3']['plan'])
    return resume, registry, plan, read_bound(plan['bundle'])


def provenance():
    return dict(job=os.environ['SLURM_JOB_ID'],baseline=BASE['baseline'],
                revision=subprocess.check_output(['/usr/bin/git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip())
