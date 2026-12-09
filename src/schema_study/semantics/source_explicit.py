"""Explicit source/atom spans over the existing sentence-indexed method."""
import copy
import json
from schema_study.semantics import source_indexed
from schema_study.semantics.semantic_evaluation import stable_hash,strict_semantic_json
from schema_study.semantics.source_adapters import exact_source_span,mask_explicit_mentions
from schema_study.execution.resource_contract import require
EXTRA = ' Each atom must additionally contain source_spans and entity_mentions arrays. source_spans must cover each atom sentence_id and contain sentence_id, start, end, quotation; use exact supplied sentence bounds and quotations, document-relative Unicode half-open offsets. entity_mentions contains only alias, start, end, text with exact atom-text-relative half-open offsets, nonoverlapping; use an empty list when no exact target mention can be verified. entity_aliases must be a JSON list containing only A and/or B, never names or a dictionary. The only component labels are entity_category, relation, context; do not output other component labels. Do not alter or infer source meaning to satisfy this structure.'
INSTRUCTION = source_indexed.INSTRUCTION + EXTRA
PROTOCOL = {**source_indexed.PROTOCOL, 'version':'explicit-source-contract/2', 'instruction':INSTRUCTION}


def validate_request(q):
    original=q['original_request'];source_indexed.validate_request(original)
    require(q['protocol']==PROTOCOL,'Explicit source protocol changed')
    for key in ('content','source_hash','source_version','document_id','candidate_id','split'):
        require(q[key]==original[key],'Fixed source identity changed')
    require(q['messages']==[{'role':'system','content':INSTRUCTION},original['messages'][1]]
            and q['prompt_hash']==stable_hash(q['messages']),'Explicit source prompt changed')
    require(q['cache_key']==stable_hash([PROTOCOL['version'],original['cache_key']]),'Explicit source request changed')
    return q


def parse(q,raw,complete=True):
    validate_request(q)
    if not complete:return source_indexed.parse(q['original_request'],raw,False)
    value=strict_semantic_json(raw);legacy=copy.deepcopy(value)
    sentences={s['sentence_id']:s for s in q['content']['sentences']};verified=[]
    for i,finding in enumerate(value['findings']):
        for j,atom in enumerate(finding['atoms']):
            require(set(atom)=={'text','component','entity_aliases','sentence_ids','source_spans','entity_mentions'},'Explicit atom fields differ')
            require(isinstance(atom['entity_aliases'],list) and isinstance(atom['source_spans'],list)
                    and atom['source_spans'] and isinstance(atom['entity_mentions'],list),'Explicit span/alias containers differ')
            ids=[s['sentence_id'] for s in atom['source_spans']]
            require(len(ids)==len(set(ids)) and set(ids)==set(atom['sentence_ids']),'Source spans must uniquely cover atom sentences')
            for span in atom['source_spans']:
                require(set(span)=={'sentence_id','start','end','quotation'} and type(span['sentence_id']) is int
                        and span['sentence_id'] in sentences,'Invalid explicit source span')
                exact_source_span(q['content']['source'],span['start'],span['end'],span['quotation'])
                parent=sentences[span['sentence_id']]
                require(parent['start']<=span['start']<span['end']<=parent['end'],'Source span outside named sentence')
            for mention in atom['entity_mentions']:
                require(set(mention)=={'alias','start','end','text'} and mention['alias'] in atom['entity_aliases'],
                        'Atom mention alias differs')
            masked=mask_explicit_mentions(atom['text'],atom['entity_mentions'])
            verified.append((i,j,copy.deepcopy(atom['source_spans']),copy.deepcopy(atom['entity_mentions']),masked))
            legacy['findings'][i]['atoms'][j]={k:atom[k] for k in ('text','component','entity_aliases','sentence_ids')}
    parsed=source_indexed.parse(q['original_request'],json.dumps(legacy),True)
    for i,j,spans,mentions,masked in verified:
        parsed['findings'][i]['atoms'][j].update(source_spans=spans,entity_mentions=mentions,masked=masked)
    parsed['protocol_version']=PROTOCOL['version'];parsed['semantic_correctness_verified']=False
    return parsed
