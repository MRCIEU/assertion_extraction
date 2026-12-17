"""Produce a read-only transfer assessment. No execution or state transitions."""
from datetime import datetime, timezone
from schema_study.execution.resource_contract import digest
from schema_study.execution.axis_costs import forecast
from .common import D,A,F,BASE,load,save,inputs,read_bound,file_hash,provenance

ROOT = 'input_length_audit/'
TRAIN='biored/train'


def verify(z):
    assert not any(z['manifest_delta'].values())
    assert z['schema_processed']+z['source_processed']==z['total']
    assert z['schema_tokens']*z['n']+z['logical_source']+z['overlap']+z['special']==z['total']
    assert z['mentions_covered']==z['mention_count'] and z['source_coverage']==1
    assert not z['mixed'] and not z['truncation']
    assert sum(map(int,z['histogram'].values()))==z['n']


def build():
    _,reg,_,_=inputs()
    identities=load(ROOT+'identity.json')
    bind=load(ROOT+'bindings.json')
    stats=load(F/'token_statistics.PRIVATE.json')
    assert bind['token_manifest']==file_hash(F/'token_statistics.PRIVATE.json')
    assert not identities['source_mismatches'] and all(all(v.values()) for v in identities['schema'].values())
    windows=load(ROOT+'windows.json')
    hardware=load('computational_equivalence/old_update.json')
    assert all(hardware['restore'].values()) and len(hardware['restore'])==7
    est=load(A/'scenario_costs.PRIVATE.json')
    here=provenance()
    note=('The source and schema are separate. At fixed weights the schema mean supplies a constant class-specific '
          'logit offset. Training changes label support, head size, gradients, the distribution of dropout draws '
          'across operations and schema length. Compare deployed conditions. Do not infer an isolated granularity effect.')
    hand=dict(version=1,generated=datetime.now(timezone.utc).isoformat(),**here,inputs=bind,
              authorised=False,hardware_receipt=False,interpretation=note,
              source_visibility='All source tokens and aligned target subwords covered. No cross-segment attention. '
               'A target pair may lack a common source window. Coverage does not guarantee use of evidence.',
              equivalence='Exact CPU encoding panel only. Never cache trainable states across examples or updates.',
              historical=dict(job='20618022',**{k:v for k,v in hardware.items() if k!='measurements'},
              measured=[{k:v for k,v in a.items() if k!='forward'} for a in hardware['measurements']]),
              conditions={})
    costs={}
    lines=['# BiomedBERT entity axis | read-only transfer review','',hand['generated'],'',
           'Baseline '+BASE['baseline']+'. Analysis '+here['revision']+'.','',
           'No execution authority or hardware receipt is conveyed. Verify the checksum index, plan and configuration digests before use.','',
           '|Condition|Maximum logical tokens|Maximum windows|Training evidence|Configuration SHA-256|',
           '|---|---:|---:|---|---|']
    for e in windows[TRAIN]:
        rows={k:t[e] for k,t in windows.items()}
        for v in rows.values():verify(v)
        assert len({(z['logical_source'],z['target_windows'],z['source_windows']) for z in windows[TRAIN].values()})==1
        if e=='E2':continue
        key='formal-v2.C.'+e+'.P3'
        ref=reg[key]['plan']
        plan=read_bound(ref)
        maxwin=max(r['max_windows'] for r in rows.values())
        maximum=max(r['logical_max'] for r in rows.values())
        checks={}
        for mode,r in plan['mode_specs'].items():
            spec=read_bound(r)[0]
            config=read_bound(spec['config_ref'])
            assert digest(config)==spec['config_sha256']==bind['configs'][key][mode]
            manifest=read_bound(spec['condition_ref'])
            canonical=plan['condition']
            assert spec['condition_ref']==plan['condition_ref']
            assert all(manifest[k]==v for k,v in canonical.items())
            assert canonical==read_bound(plan['evaluation_reuse']['validation_panel'])['condition']
            assert digest(canonical)==spec['condition_sha256']
            assert config['scientific']==hardware['training_config']['scientific']
            runtime=config['runtime']
            assert maximum<=runtime['max_context_tokens']
            prior=hardware['training_config']['runtime']
            changes={k:[prior.get(k),v] for k,v in runtime.items() if prior.get(k)!=v}
            assert not set(changes)-{'max_context_tokens','hardware_validated','checkpoint_interval_steps','prediction_storage'}
            profile=plan['profiles'][mode]
            if e in ('E3','E4','E5'):
                x=profile['transfer_review']
                assert maxwin==x['maximum_windows'] and x['configuration']==digest(config)
                read_bound(x['prior_evidence'])
                assert read_bound(x['prior_update'])['windows']==560
            checks[mode]=dict(config=digest(config),config_file=spec['config_ref'],spec=r,
                              condition=spec['condition_sha256'],runtime_changes=changes,profile=profile)
        extrapolate=maxwin>35 or maximum>hardware['logical_max']
        decision='Additional hardware verification required' if extrapolate else 'Existing evidence applicable to capacity only'
        requirement=('Verify a genuine 36-window case, peak training and evaluation memory and strict restart at the formal limits. '
                     if extrapolate else 'Confirm current condition-specific runtime binding. ')
        requirement+='Require the prescribed checkpoint-specific FP32 comparison at first development and selected checkpoint, and the applicable formal receipt.'
        hand['conditions'][key]=dict(condition=key,configuration=checks,plan=ref,peak_windows=maxwin,peak_logical=maximum,
                        populations=rows,cpu='Verified input identities, token totals, offsets and development panel.',
                        review='Scientific design issue requiring review for a granularity-only claim.',
                        recommendation=decision,required=requirement,paired=plan['evaluation_reuse'])
        lines.append(f"|{e}/P3|{maximum}|{maxwin}|{decision}|{checks['train']['config']}|")
        base=est[key]
        check=forecast(stats,'C',e+'/P3')
        assert check['seconds']==base['seconds']
        # Margins test sensitivity only, never a reservation.
        mid=base['seconds']['central']
        additional=len(base['allocation_plan_seconds']['train'])-1
        costs[key]=dict(original=base,operational_seconds=mid,additional_savings_credited=0,
               sensitivity_seconds=mid+900*additional,extra_restarts=additional,
               hypothetical_document_grouping={k:dict(fifo8_tokens=v['fifo_eval_tokens'],one_pass_tokens=v['ideal_eval_tokens'])
                    for k,v in rows.items() if k!=TRAIN},hypothetical_seconds=None)
    save('resource_projections/scenarios.json',dict(units='seconds unless specified',conditions=costs,
       sensitivity='15 extra minutes per additional planned training segment beyond the first, if not covered by the existing residual. No empirical speed discount.',
       assumptions='One fixed checkpoint and one cache per split. FIFO in candidate ID order is illustrative. Evaluation order and process boundaries matter.'))
    lines.extend(['','The historical RTX 3090 update covered 16 × 35 windows, with a maximum of 15,607 logical tokens. Seven restart comparisons passed. '
        'The historical checkpoint is a validation checkpoint and cannot initialise a formal condition. E3 and E4 fit within the observed training workload. '
        'E5 requires a real maximum-length hardware check. Treat the development cache and the selected checkpoint separately.','',hand['source_visibility'],'',note,'',hand['equivalence']])
    save(ROOT+'entity_axis_readiness.json',hand)
    (D/ROOT/'entity_axis_readiness.md').write_text('\n'.join(lines)+'\n')
    print('ready handoff',list(hand['conditions']))
    return hand,costs


if __name__=='__main__':
    build()
