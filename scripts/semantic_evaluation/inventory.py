"""Count available inputs. Never assign a semantic score to an unmeasured observation."""
import os
from collections import Counter
from pathlib import Path
import sys
from freeze import freeze, read, check, file_hash, read_bound, stable_hash
from schema_study.source_grounded.measure import coverage
from schema_study.source_grounded.pilot import CONDITIONS


def historical(evidence,controls):
    reasons=[]
    review=[]
    for r,z in zip(evidence['cases'],controls):
        old=r['legacy']['result']['source']
        items=[]
        for f in old['findings']:
            for a in f['atoms']:
                items.append(dict(finding=f['finding_id'],component=a['component'],
                    atom_hash=stable_hash(a),source_available=a['source_available'],
                    masking=a['masked']['status'],entity_issues=a['entity_resolution']['unavailable']))
        reasons.append(dict(case=r['ordinal'],legacy_status=old['status'],scope_excluded=[
            {k:v for k,v in x.items() if k!='original_atom'} for x in old.get('unavailable_original_atoms',[])],
            retained_for_audit_only=items,revised='not_generated',human_review=None))
        # Keep source and reconstructed units, with certainty and automatic predictions hidden.
        review.append(dict(case=r['ordinal'],indexed_evidence=z['source']['request']['content'],
             provisional=[{k:v for k,v in f.items() if k!='certainty'} for f in old['findings']],
             out_of_scope=old.get('unavailable_original_atoms',[]),complete=old['complete'],
             source_correspondence=None,scientific_fidelity=None,missing_atoms=None,context=None,
             reviewer=None,review_status='historical_only'))
    return reasons,review


def inventory(out):
    manifest=read(out/'pilot_sampling/FROZEN.PRIVATE.json')
    binding=read(out/'resource_records/inputs.PRIVATE.json')
    ref=read(out/'certainty/frame_links.PRIVATE.json')['candidates']
    selection=read_bound(binding['links'])['selection']
    controls=read(out/'certainty/four_cases.PRIVATE.json')
    evidence=read(out/'source_validation/evidence.PRIVATE.json')
    legacy,blind=historical(evidence,controls)
    check(len(legacy)==4 and len(ref)==1997 and set(ref)==set(selection),'Reference inventory drift')
    freeze(out/'human_review/historical_sources_blind.PRIVATE.json',blind)
    selected={r['candidate_id']:r for r in manifest['rows']}
    prompts=read_bound(manifest['source_requests'])
    check(len(selected)==len(prompts)==48 and not manifest['execution_enabled'],'Disabled pilot required')
    index={}
    for q in prompts:
        cid=q['candidate_id']
        r=selected[cid]
        check(q['cache_key']==r['source_key'] and cid not in index and
              selection[cid]['native']==r['native'] and ref[cid]==r['links'],'Source linkage drift')
        index[cid]=dict(request=q['cache_key'],views={})
        for k,v in r['views'].items():
            if v and v['named']['status']=='verbalised':
                index[cid]['views'][k]=stable_hash([r['blind_id'],v['named']['text']])
            else:
                index[cid]['views'][k]=None
    expected={v for i in index.values() for v in i['views'].values() if v}
    actual=[key for row in read(out/'human_review/blind.PRIVATE.json') for key,text in row['assertions']]
    check(len(actual)==len(expected) and set(actual)==expected,'Missing blind items')
    freeze(out/'human_review/unblinding_key.PRIVATE.json',index)
    statuses=Counter()
    subset=Counter()
    rows=[]
    groups={}
    for cid,z in ref.items():
        check(set(z['outcomes'])==CONDITIONS and
              z['normalised_prediction_hash']==stable_hash(selection[cid]['native']),'Prediction correspondence')
        for condition,o in z['outcomes'].items():
            d=o['detected']
            status='invalid' if d is None else ('positive' if d else 'miss')
            statuses[status]+=1
            if cid in selected:
                subset[status]+=1
            row=dict(candidate=cid,corpus=z['sampling']['corpus'],condition=condition,
                     weight=z['sampling']['sampling_weight'],pilot=cid in selected,
                     status=status,original_status=o['status'],finding=None,source='not_generated',
                     support={'miss':'no_positive_assertion','invalid':'invalid_output','positive':'no_accepted_finding'}[status],
                     conditional_completeness='no_accepted_atoms' if d else 'ineligible_or_invalid',
                     N=None,K=None,unknown=None,coverage=None,semantic_review=None)
            rows.append(row)
            groups.setdefault((row['corpus'],condition),[]).append(row)
    estimates=[dict(corpus=k[0],condition=k[1],**coverage(v,design='reference')) for k,v in sorted(groups.items())]
    check(len(rows)==11982 and sum(subset.values())==288 and len(estimates)==12 and
          all(not r['known_denominator'] and r['overall'] is None for r in estimates),'Incomplete status accounting')
    detail=freeze(out/'semantic_measurements/exclusions.PRIVATE.json',
                 dict(reference=rows,legacy=legacy,estimates=estimates,assessed=0,final_positive_union=False))
    summary=dict(manifest_sha256=file_hash(out/'pilot_sampling/FROZEN.PRIVATE.json'),
             details=detail,statuses=statuses,pilot_statuses=subset,distinct_reviews=len(actual),
             original_slots=len(rows),eligible_source_denominator=None,measured_pairs=0,
             support=None,completeness=None,coverage=None,human_decisions=0)
    freeze(out/'semantic_measurements/summary.PRIVATE.json',summary)
    print('Verified measurement inventory',len(rows),len(actual),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'Scheduled CPU only')
    inventory(Path(sys.argv[1]).resolve())
