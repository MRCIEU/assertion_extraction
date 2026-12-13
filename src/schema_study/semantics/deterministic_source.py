"""Exact CPU source/mention resolution; no fuzzy matching or semantic endorsement.

The model selects scientific findings and propositions. Source character offsets
come from the immutable sentence index. Atom offsets require explicit, uniquely
justified references to the fixed target identities. Unavailable is not zero.
"""
import copy,json
from schema_study.semantics import source_indexed,source_explicit
from schema_study.semantics.semantic_evaluation import stable_hash,strict_semantic_json
from schema_study.semantics.source_adapters import mask_explicit_mentions,certainty_link
from schema_study.execution.resource_contract import require
INSTRUCTION = source_indexed.INSTRUCTION + ' Each atom must additionally contain entity_references: a list of {alias, text, occurrences}. Alias is A or B; text is an exact supplied target name copied verbatim into this atom, or the literal canonical alias A/B explicitly used for that target. occurrences is unique, or all only when every exact occurrence in the atom refers to that same target. If identity is uncertain, use no reference and retain the alias as unavailable. Do not generate character offsets, source_spans, entity_mentions, repeated original quotations or other metadata. Preserve qualifications, negation and scientific meaning; do not paraphrase solely to create a match. Return complete JSON within the fixed token allowance; truncated output remains incomplete.'
PROTOCOL={**source_indexed.PROTOCOL,'version':'deterministic-source-reference/1','instruction':INSTRUCTION}


def occurrences(text,quote,*,entity=False):
    if not isinstance(quote,str) or not quote:return []
    out=[];at=0
    while True:
        i=text.find(quote,at)
        if i<0:return out
        e=i+len(quote);at=i+1
        if entity and ((quote[0].isalnum() and i and text[i-1].isalnum()) or
                       (quote[-1].isalnum() and e<len(text) and text[e].isalnum())):continue
        out.append((i,e))


def exact_quotation(sentence,quote):
    found=occurrences(sentence['quotation'],quote)
    if len(found)!=1:return {'status':'unavailable','reason':'missing_correspondence' if not found else 'multiple_correspondences'}
    a,b=found[0];return {'status':'available','sentence_id':sentence['sentence_id'],'start':sentence['start']+a,'end':sentence['start']+b,'quotation':quote}


def resolve_mentions(atom,refs,entities):
    allowed={e['role'].upper():{m['text'] for m in e['mentions']} for e in entities}
    verified=[];unavailable=[];seen=set()
    for ref in refs:
        require(isinstance(ref,dict) and set(ref)=={'alias','text','occurrences'},'Invalid exact entity reference')
        alias,text,mode=ref['alias'],ref['text'],ref['occurrences']
        require(alias in ('A','B') and alias in atom['entity_aliases'] and mode in ('unique','all'),'Reference alias or occurrence policy differs')
        reason=None
        if text!=alias and (text not in allowed[alias] or any(text in names for a,names in allowed.items() if a!=alias)):
            reason='unsupported_or_ambiguous_entity_identity'
        found=occurrences(atom['text'],text,entity=True)
        if reason is None and (not found or (len(found)>1 and mode!='all')):
            reason='missing_correspondence' if not found else 'multiple_correspondences'
        if reason:unavailable.append({'alias':alias,'text':text,'reason':reason});continue
        for a,b in found:
            key=(alias,a,b,text)
            if key not in seen:verified.append({'alias':alias,'start':a,'end':b,'text':text});seen.add(key)
    ordered=sorted(verified,key=lambda x:(x['start'],x['end']))
    if any(a['end']>b['start'] for a,b in zip(ordered,ordered[1:])):
        unavailable.append({'reason':'overlapping_or_ambiguous_entity_identity'});ordered=[]
    resolved={m['alias'] for m in ordered}
    for alias in atom['entity_aliases']:
        if alias not in resolved and not any(x.get('alias')==alias for x in unavailable):unavailable.append({'alias':alias,'reason':'no_verified_reference'})
    # Partial masking would leave target names visible and change the primary metric.
    masked=({'status':'unavailable','reason':'unresolved_target_references','masked_text':None}
            if unavailable else mask_explicit_mentions(atom['text'],ordered))
    return {'verified_mentions':ordered,'unavailable':unavailable,'masked':masked}


def request(indexed):
    source_indexed.validate_request(indexed)
    q=copy.deepcopy(indexed);q.update(original_request=indexed,protocol=PROTOCOL,
        messages=[{'role':'system','content':INSTRUCTION},indexed['messages'][1]],
        cache_key=stable_hash([PROTOCOL['version'],indexed['cache_key']]))
    q['prompt_hash']=stable_hash(q['messages']);return q


def validate_request(q):
    original=q['original_request'];source_indexed.validate_request(original)
    expected=request(original)
    for k in ('content','protocol','source_hash','messages','cache_key','prompt_hash'):
        require(q[k]==expected[k],'Deterministic source request identity changed')
    return q


def process(q,raw,complete=True,*,legacy=False,certainty=None):
    if legacy:source_explicit.validate_request(q)
    else:validate_request(q)
    original=q['original_request'];provenance={'raw_response_sha256':stable_hash(raw),'original_request_identity':q['cache_key'],
        'original_protocol':q['protocol']['version'],'processing_protocol':PROTOCOL['version'],'legacy_recovery':legacy,
        'raw_response_unchanged':True,'human_review_completed':False,'semantic_correctness_verified':False}
    if not complete:return {**provenance,'status':'incomplete_output','complete':False,'findings':[]}
    try:value=strict_semantic_json(raw)
    except (ValueError,TypeError):return {**provenance,'status':'malformed_output','complete':False,'findings':[]}
    base=copy.deepcopy(value);extras=[];rejected=[]
    if legacy:
        kept=[]
        for fi,f in enumerate(base['findings']):
            atoms=[]
            for ai,a in enumerate(f['atoms']):
                if not set(a['sentence_ids']) <= set(f['sentence_ids']):
                    rejected.append({'finding_ordinal':fi,'atom_ordinal':ai,'original_atom':copy.deepcopy(a),
                                     'status':'unavailable','reason':'atom_source_outside_selected_finding'})
                else:atoms.append(a)
            f['atoms']=atoms
            if atoms:kept.append(f)
        base['findings']=kept
        if rejected and not kept:
            base.update(status='unavailable',complete=False,reason='No atom has source references within its selected finding')
    for f in base['findings']:
        for atom in f['atoms']:
            if legacy:
                refs=[{'alias':m['alias'],'text':m['text'],'occurrences':'unique'} for m in atom.get('entity_mentions',[])]
                spans=copy.deepcopy(atom.get('source_spans',[]))
            else:
                require(set(atom)=={'text','component','entity_aliases','sentence_ids','entity_references'},'Revised atom fields differ')
                refs=atom['entity_references'];spans=None
            require(isinstance(refs,list),'Entity references must be a list')
            extras.append((refs,spans))
            for key in list(atom):
                if key not in ('text','component','entity_aliases','sentence_ids'):del atom[key]
    parsed=source_indexed.parse(original,json.dumps(base),True)
    sentences={s['sentence_id']:s for s in original['content']['sentences']};cursor=0;missing=0
    for finding in parsed['findings']:
        finding['certainty']=certainty_link({**finding,'source_hash':parsed['source_hash']},certainty or {})
        for atom in finding['atoms']:
            refs,spans=extras[cursor];cursor+=1;source=[]
            if spans is None:
                source=[{'status':'available',**sentences[i]} for i in atom['sentence_ids']]
            else:
                ids=[s.get('sentence_id') for s in spans]
                if len(ids)!=len(set(ids)) or set(ids)!=set(atom['sentence_ids']):
                    source=[{'status':'unavailable','reason':'source_sentence_correspondence_incomplete'}]
                else:
                    for span in spans:
                        sid=span['sentence_id']
                        source.append(exact_quotation(sentences[sid],span.get('quotation')))
            source_ok=bool(source) and all(s['status']=='available' for s in source)
            resolution=resolve_mentions(atom,refs,original['content']['entities'])
            atom.update(source_resolution=source,entity_resolution=resolution,
                        source_spans=[{k:s[k] for k in ('sentence_id','start','end','quotation')} for s in source if s['status']=='available'],
                        entity_mentions=resolution['verified_mentions'],
                        masked=resolution['masked'] if source_ok else {'status':'unavailable','reason':'unresolved_source_correspondence','masked_text':None},
                        source_available=source_ok,semantic_correctness_verified=False)
            if not source_ok or resolution['masked']['status']!='available':missing+=1
    return {**parsed,**provenance,'status':parsed['status'] if not (missing or rejected) else 'structurally_recovered_with_unavailable',
            'source_selection_status':parsed['status'],'unavailable_atoms':missing+len(rejected),'generated_atoms':cursor+len(rejected),'unavailable_original_atoms':rejected,
            'complete':parsed['complete'],'structural_processing_complete':True}
