"""Guarded A/B/C/D composition. Construction and validation never load weights."""
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from schema_study.execution.bp1_execution import allocation_check, digest, file_checks, manifest_check, require, sbatch_argv
from schema_study.execution.resource_contract import bind_workload, validate_approval, validate_proposal
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.slurm_accounting import SlurmAccounting
from schema_study.design.joint_contract import identity, parse_output


def read_bound(ref):
    path = Path(ref['path'])
    require(path.is_absolute() and path.is_file() and digest(path) == ref['sha256'], 'Bound integration artifact changed')
    return json.loads(path.read_text())


def profile_resources(profile, mode, gpu_profile=None):
    """One approved project profile can bind distinct, exact smoke allocations."""
    if 'compatible_resources_by_mode' in profile:
        require(gpu_profile in profile['compatible_resources_by_mode'].get(mode,{}),'Compatible GPU profile absent')
        return profile['compatible_resources_by_mode'][mode][gpu_profile]
    if 'resources_by_mode' in profile:
        require('resources' not in profile, 'Ambiguous scheduler resource profile')
        require(mode in profile['resources_by_mode'], 'Mode absent from approved resource profile')
        return profile['resources_by_mode'][mode]
    return profile['resources']


class IntegratedBinding:
    task_version = 'integrated-task-v1'

    def __init__(self, plan, refs):
        manifest_check(plan, execute=True)
        self.plan, self.refs = plan, refs
        require(plan["git_executable"] == refs["environment"]["scheduler_executables"]["git"], "Git executable differs from environment")
        self.task = refs['task']
        if plan['limits'].get('prefix_build_requests', 0):
            require('production_wave' in self.task, 'Explicit prefix builds need the production task validator')
        if self.task.get('functional_smoke_contract') == 'stage4s/v1':
            from schema_study.execution.smoke_observation import require_permissions
            require_permissions(refs['approval'], plan['execution_id'])
        require(self.task.get('version') == self.task_version, 'Integrated task contract absent')
        require(self.task.get('accepted') is True, 'Task preparation not accepted')
        self.profile = read_bound(self.task['resource_profile'])
        self.workload = read_bound(self.task['resource_workload'])
        self.proposal = read_bound(self.task['resource_proposal'])
        self.schema = read_bound(self.task['schema'])
        validate_approval(refs['approval'])
        validate_proposal(refs['approval'], self.proposal)
        bind_workload(refs['approval'], self.proposal, self.workload)
        require(plan['resource_identity'] == self.proposal['identity'], 'Resource identity mismatch')
        require(plan['execution_id'] == self.proposal['execution_id'], 'Execution identity mismatch')
        require(plan['repository_commit'] == self.proposal['identity']['repository_commit'], 'Code identity mismatch')
        require(plan['resources']['gpus'] == self.proposal['gpus'], 'GPU count mismatch')
        for key in ('account','partition'):
            require(plan['resources'][key] == self.proposal['scheduler'][key], 'Scheduler scope mismatch')
        # Bind CPU, RAM, QOS and typed GRES to the verified profile, not arbitrary plan values.
        require(plan['resources'] == profile_resources(self.profile, plan['mode'],plan.get('gpu_profile')), 'Full scheduler profile differs')
        require(plan.get('gpu_profile')==self.proposal.get('gpu_profile'),'Selected GPU profile differs')
        expected_identity = self.expected_identity()
        for key, expected in expected_identity.items():
            require(self.proposal['identity'][key] == expected, 'Approved asset/task identity differs: '+key)
        self.ledger = ResourceLedger(refs['approval']['ledger_path'], refs['approval'], self.profile, self.workload)
        self.accounting = SlurmAccounting(self.profile)
        self.claimed = self.assets_validated = self.allocation_validated = self.task_validated = False
        self.loaded = False

    def expected_identity(self):
        refs, plan = self.refs, self.plan
        return {'model': identity(refs['model']),
            'tokenizer': identity(refs['tokenizer']['identity']), 'environment': identity(refs['environment']),
            'entity_schema': self.schema['schema_id'], 'predicate_schema': self.schema['predicate_source_sha256'],
            'prompt': self.task['prompt_version'], 'dataset_version': self.task['population_id'],
            'backend': 'transformers', 'seed': 13, 'decoding': identity(plan['decoding'])}

    def snapshot(self):
        return self.accounting.snapshot(since=self.ledger.accounting_since(), user=self.profile['user'])

    @contextmanager
    def claim_existing_reservation(self, manifest_sha256, job_id):
        with self.ledger.claim_existing_reservation(self.plan['execution_id'], manifest_sha256, job_id, self.snapshot()):
            self.claimed = True
            try:
                yield
            finally:
                self.claimed = False
                # Never release a reservation on failure or infer terminal sacct from process exit.

    def validate_environment(self):
        require(self.claimed, 'Reservation must be claimed before environment checks')
        require(os.environ.get('PYTHONNOUSERSITE') == '1', 'User site must be disabled')
        require(Path(sys.executable).absolute() == Path(self.plan['python']).absolute(), 'Interpreter changed')
        for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_IMPLICIT_TOKEN'):
            require(os.environ.get(key) == '1', 'Offline environment required')
        if 'scientific_identity' in self.refs['environment']:
            if not hasattr(self,'scientific_environment_core'):
                from schema_study.execution.scientific_environment import verify_runtime
                self.scientific_environment_core=verify_runtime(self.refs['environment'])
            return
        for name, version in self.refs['environment']['versions'].items():
            require(importlib.metadata.version(name) == version, 'Environment version changed')
    def validate_assets(self):
        require(self.claimed and self.allocation_validated, 'Device gate must pass before checkpoint verification')
        self.validate_environment()
        if hasattr(self,'scientific_environment_core'):
            from schema_study.execution.scientific_environment import verify_large_binaries
            verify_large_binaries(self.scientific_environment_core)
        from schema_study.extraction.prepared_qwen import load_tokenizer, verified_identity, validate_configuration
        validate_configuration(self.refs['model'])
        require(self.refs['model']['seed'] == 13, 'Only seed 13 is accepted')
        model_config = json.loads((Path(self.refs['model']['checkpoint_path'])/'config.json').read_text())
        require(self.plan['limits']['max_sequence_tokens'] <= model_config['max_position_embeddings'], 'Sequence exceeds the frozen checkpoint context limit')
        started = time.perf_counter()
        verified_identity(self.refs['model'], tokenizer_only=False)
        self.checkpoint_verification_seconds = time.perf_counter()-started
        self.tokenizer, token_identity = load_tokenizer(self.refs['model'])
        require(token_identity == self.refs['tokenizer']['identity'], 'Tokenizer identity changed')
        self.assets_validated = True

    def validate_allocation(self, job, env, devices):
        require(self.claimed, 'Reservation required before device validation')
        allocation_check(self.plan, job, env, devices)
        self.allocation_validated = True

    def prepare_task(self):
        require(self.claimed and self.assets_validated and self.allocation_validated, 'Allocation gates incomplete')
        if 'production_wave' in self.task:
            from schema_study.execution.production_execution import prepare_wave
            return prepare_wave(self)
        from schema_study.extraction.prepared_qwen import render_tokens
        from schema_study.execution.bp1_smoke import check_population
        rows = read_bound(self.task['rows'])
        require(isinstance(rows, list) and rows, 'Empty task')
        training = self.plan['mode'].startswith('lora')
        for row in rows:
            require(row['schema_id'] == self.schema['schema_id'], 'Schema identity mismatch')
            require(row['population_id'] == self.task['population_id'], 'Population identity mismatch')
            require(row['prompt_sha256'] == identity(row['messages']), 'Prompt identity mismatch')
            require(row['prompt_version'] == self.task['prompt_version'], 'Prompt version mismatch')
            require(row['condition'] in self.task['conditions'], 'Unapproved condition')
            if not training:
                require('assistant' not in row and 'target' not in row, 'Inference/gold separation violated')
            rendered = render_tokens(self.tokenizer, row['messages'], row.get('assistant') if training else None)
            if training:
                require(row['input_ids'] == rendered['input_ids'] and row['prompt_tokens'] == rendered['prompt_tokens'], 'Training sequence/boundary changed')
            else:
                require(row['prompt'] == rendered['rendered_prompt'] and row['input_tokens'] == rendered['prompt_tokens'], 'Inference tokenization changed')
            expected = identity(rendered['input_ids'][:rendered['prompt_tokens']])
            require(row['input_sha256'] == expected, 'Token sequence identity mismatch')
        actual_tokens = check_population(self.plan['mode'], rows, self.plan['limits'])
        require(actual_tokens <= self.plan['limits']['max_total_input_tokens'], 'Actual token budget exceeded')
        # Hash-bound rows must also have exactly the approved atomic item identities.
        units = [u for u in self.workload['units'] if u['unit_id'] in self.proposal['unit_ids']]
        measured_items = [i for u in units for i in u['items']]
        approved_items = [i['item_id'] for i in measured_items]
        for index, measured in enumerate(measured_items):
            row = rows[index % len(rows)]
            require(measured['input_sha256'] == row['input_sha256'], 'Approved token sequence differs')
            require(measured['input_tokens'] == (row['prompt_tokens'] if training else row['input_tokens']), 'Approved prompt token count differs')
            require(measured['target_tokens'] == (len(row['input_ids'])-row['prompt_tokens'] if training else 0), 'Approved target token count differs')
            require(measured['condition']['entity']+'/'+measured['condition']['predicate'] == row['condition'], 'Approved condition differs')
        if not training:
            require(approved_items == [x['request_id'] for x in rows], 'Workload/request identities differ')
        else:
            require(len(approved_items) == self.plan['limits']['max_steps'] * 16, 'Training presentation budget differs')
            require(self.task['presentation_request_ids'] == [rows[i % len(rows)]['request_id'] for i in range(len(approved_items))], 'Training presentation order differs')
        self.task_validated = True
        return rows

    def load_assets(self, *, training, formal_adapter=None):
        require(all((self.claimed,self.assets_validated,self.allocation_validated,self.task_validated)), 'Mandatory gates incomplete')
        require(not self.loaded, 'One model load per allocation; no implicit retry')
        require(training == self.plan['mode'].startswith('lora'), 'Backend mode changed')
        require(self.plan['resources']['gpus'] == 1, 'Neural loading prohibited in CPU preparation')
        if formal_adapter is not None:
            require(not training, 'Formal evaluation adapter cannot enter training')
            from schema_study.execution.formal_acceptance import validate_formal_adapter
            adapter_manifest = read_bound(formal_adapter['manifest'])
            expected = formal_adapter['expected_identity']
            require(expected['base_model'] == self.refs['model']['model_id'] and expected['base_revision'] == self.refs['model']['revision'], 'Adapter belongs to another base')
            adapter_sha = validate_formal_adapter(adapter_manifest, expected, formal_adapter['root'])
            require(adapter_sha == self.proposal['identity']['adapter'], 'Actual approved adapter differs')
        else:
            require(self.proposal['identity']['adapter'] == 'none' or training, 'SFT evaluation requires a separately approved adapter binding')
        # Asset hashing/token checks may take time after the one-time claim.
        # Recheck grant lifetime immediately before the irreversible model load.
        validate_approval(self.refs['approval'])
        manifest_check(self.plan, execute=True)
        self.loaded = True
        from schema_study.extraction.prepared_qwen import load_verified_model
        loaded = load_verified_model(self.refs['model'])
        model = loaded['model']
        self.load_measurements = loaded.get('timing', {})
        started = time.perf_counter()
        model.to('cuda:0')
        self.load_measurements['device_transfer_seconds'] = time.perf_counter()-started
        # Return the base only. The training lifecycle owns adapter injection.
        if formal_adapter is not None:
            from schema_study.execution.formal_acceptance import load_accepted_adapter
            model = load_accepted_adapter(self, model, adapter_manifest, expected, formal_adapter['root'])
        return model, self.tokenizer

    def classify_output(self, row, raw, *, complete=True):
        e,p = row['condition'].split('/')
        el = next(x['categories'] for x in self.schema['levels'] if x['level_id']==e)
        pl = next(x['categories'] for x in self.schema['predicate_levels'] if x['level_id']==p)
        parsed = parse_output(raw, [x['label'] for x in el], [x['label'] for x in pl], complete=complete)
        return {**parsed, 'format_valid': parsed['status'] in ('valid_positive','valid_negative') or (parsed['status']=='invalid_label_or_shape' and parsed.get('reason')!='invalid_shape'),
                'category_valid': parsed['status'] in ('valid_positive','valid_negative')}

    def prediction_metadata(self, row):
        return {k: row[k] for k in ('request_id','candidate_id','condition','schema_id',
                                   'population_id','prompt_version','prompt_sha256') } | {
            'execution': self.proposal['identity'], 'resource_record_id': self.plan['execution_id'],
            'token_ids_sha256': row['input_sha256'], 'synthetic': False}

    def cpu_prepare(self, output):
        raise ValueError('Research CPU preparation uses its explicit offline driver; this GPU runtime cannot expand tasks')

    def reconcile_terminal(self):
        return self.ledger.reconcile(self.snapshot())


def integrate(plan, refs):
    """Return a binding with closed load gates; no weights, CUDA or downloads here."""
    if plan["mode"] == "cuda_diagnostic":
        from schema_study.execution.cuda_diagnostic import DiagnosticBinding
        return DiagnosticBinding(plan, refs)
    if refs.get('task', {}).get('version') == 'semantic-task-v2':
        from schema_study.source_grounded.evidence_runtime import EvidenceBinding, FindingBinding
        contract=refs['task'].get('protocol')
        if isinstance(contract,dict) and contract.get('version')==FindingBinding.version:
            return FindingBinding(plan,refs)
        return EvidenceBinding(plan, refs)
    if refs.get('task', {}).get('version') == 'semantic-task-v1':
        from schema_study.semantics.semantic_runtime import SemanticBinding
        return SemanticBinding(plan, refs)
    return IntegratedBinding(plan, refs)


def submit(manifest, repository, log_dir):
    """One future approved scheduler transaction. Never called by Stage 4I GPU prep.

    An uncertain response leaves durable intent and reservation intact. Operators
    must recover by the unique comment; this function has no retry or cancellation.
    """
    manifest, repository, log_dir = map(Path,(manifest,repository,log_dir))
    plan = json.loads(manifest.read_text())
    manifest_check(plan, execute=True)
    refs = file_checks(plan, repository)
    binding = integrate(plan, refs)
    require(plan['synthetic'] is False, 'Research transaction cannot reuse synthetic test approval')
    require(refs['approval'].get('synthetic_cpu_only') is not True, 'Synthetic approval cannot submit research')
    args = sbatch_argv(plan, repository, manifest, log_dir)
    args.remove('--test-only')
    args[0] = binding.profile['scheduler_executables']['sbatch']
    require(Path(args[0]).is_absolute(), 'Pinned scheduler executable required')
    token = binding.ledger.reserve(binding.proposal, binding.snapshot())
    require(token == plan['reservation_id'], 'Reservation token mismatch')
    binding.ledger.bind_execution_manifest(plan['execution_id'], manifest)
    binding.ledger.begin_submission(plan['execution_id'], binding.snapshot())
    args[1:1] = ['--parsable','--comment='+token]
    # Exactly one attempt after durable intent. Timeout/parse error never frees budget.
    result = subprocess.run(args, capture_output=True, text=True, timeout=60, check=True)
    match = re.fullmatch(r'([0-9]+)(?:;[A-Za-z0-9_.-]+)?\n?', result.stdout)
    require(match is not None, 'Uncertain scheduler response; recover by comment')
    binding.ledger.bind_job(plan['execution_id'], match[1])
    return {'job_id':match[1], 'reservation_id':token, 'reconciliation_required':True}
