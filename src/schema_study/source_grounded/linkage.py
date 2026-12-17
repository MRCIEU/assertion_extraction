"""Link reviewed fixed findings to all six conditions without executing NLI."""
from schema_study.semantics.deterministic_source import process
from schema_study.semantics.semantic_evaluation import stable_hash
from .measure import plan_finding, describe, unique_requests
from .pilot import check, CONDITIONS


def assess(row, request, receipt, review, sentences, scores):
    """Reparse exact raw text. Require a decision bound to the full unedited denominator."""
    check(row['source_key']==request['cache_key']==receipt['key']
          and row['candidate_id']==request['candidate_id']
          and receipt['input_identity']==request['input_ids_sha256']
          and set(row['views'])==set(row['links']['outcomes'])==CONDITIONS,
          'Unmatched source, input or condition')
    check(receipt.get('finish_reason')=='eos' and stable_hash(receipt['raw'])==receipt['raw_sha256'],
          'Incomplete or changed source output')
    parsed=process(request,receipt['raw'])
    findings=parsed['findings']
    check(parsed['complete'] and parsed['source_selection_status']=='located' and findings
          and review['accepted'] is True and review['reviewer']
          and review['request_hash']==stable_hash(request) and review['raw_sha256']==receipt['raw_sha256'],
          'Complete source review required')
    check(review['denominator_hash']==stable_hash(findings),'Reference denominator changed')
    check(len(sentences)==len(request['content']['sentences']),'Missing sentence link')
    all_rows=[]
    totals=[]
    counts=[]
    sentence_links=[]
    for f in findings:
        fid=f['finding_id']
        linked=[]
        for i in f['sentence_ids']:
            s=request['content']['sentences'][i]
            item=sentences[i]
            original=item['sentence']
            check((original['text'],original['char_start'],original['char_end'])==
                  (s['quotation'],s['start'],s['end']) and item['occurrences'] and
                  all(str(x['document_id'])==str(row['document_id']) for x in item['occurrences']),
                  'Foreign sentence')
            linked.append(dict(index=i,**item))
        sentence_links.append(dict(finding=fid,sentences=linked,outcomes=row['links']['outcomes']))
        for key in sorted(CONDITIONS):
            outcome=row['links']['outcomes'][key]
            view=row['views'][key]
            base=dict(corpus=row['dataset'],condition=key,candidate=row['candidate_id'],
                      weight=row['sampling']['sampling_weight'],finding=fid,N=len(f['atoms']))
            if outcome['detected'] is not True:
                status='miss' if outcome['detected'] is False else 'invalid'
                check(view is None or view['named']['status']=='no_positive_assertion','Positive output conflict')
                counts.append(dict(**base,status=status,K=0 if status=='miss' else None,unknown=None))
                continue
            pairs=plan_finding(request['content'],f,view,eligible=True)
            judgments,results=describe(pairs,scores)
            all_rows.extend(dict(**r,condition=key) for r in judgments)
            totals.extend(dict(**r,condition=key) for r in results)
            primary,=[r for r in results if r['direction']=='completeness'
                      and r['variant']=='masked' and r['component']=='all']
            check(primary['eligible']==base['N'],'Denominator loss')
            counts.append(dict(**base,status='positive',K=primary['entailed'],
                               unknown=base['N']-primary['evaluable']))
    return dict(rows=all_rows,summaries=totals,coverage_rows=counts,sentence_links=sentence_links,
                unique=unique_requests(all_rows),candidate=row['candidate_id'],document=row['document_id'],
                denominator_hash=review['denominator_hash'],review_hash=stable_hash(review))
