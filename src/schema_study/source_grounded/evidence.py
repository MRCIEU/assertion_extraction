"""Independent source checks. No automatic biomedical or human acceptance."""
from collections import Counter
from .pilot import check


def sentence_evidence(candidate, sentences):
    """Minimum annotated sentence distance. A missing endpoint remains unavailable."""
    text = candidate['source_text']
    previous = 0
    for sentence in sentences:
        start, end = sentence['char_start'], sentence['char_end']
        check(previous <= start < end <= len(text) and text[start:end] == sentence['text'],
              'Sentence offsets do not match this source')
        previous = end
    indices = {}
    unmatched = 0
    mentions = 0
    for side in ('a', 'b'):
        indices[side] = set()
        for m in candidate['mentions_' + side]:
            mentions += 1
            start, end = m['start'], m['end']
            check(0 <= start < end <= len(text) and text[start:end] == m.get('text',text[start:end]),
                  'Foreign mention')
            locations = {i for i,s in enumerate(sentences)
                         if s['char_start'] <= start and end <= s['char_end']}
            unmatched += int(not locations)
            indices[side].update(locations)
    gap = min((abs(a-b) for a in indices['a'] for b in indices['b']), default=None)
    return dict(distance=gap, mentions=mentions, unaligned=unmatched,
                has_both=gap is not None, endpoint_count=sum(map(bool,indices.values())))


def validate_frame(frame, requests, items):
    """Offline and runtime checks for the versioned, mixed-corpus panel."""
    rows = frame['rows']
    check(frame['protocol']=='balanced-detection-diversity/1' and frame['pilot_use']=='methods_only'
          and not frame['population_estimation'], 'Wrong pilot design')
    check(len(rows)==len(requests)==len(items)==48, 'Incomplete frame')
    check(Counter(x['dataset'] for x in rows)=={'biored':24,'bc8':24}, 'Wrong corpus balance')
    for key in ('candidate_id','request_id','cache_key'):
        check(len({x[key] for x in requests})==48, 'Duplicate pilot item')
    for row, q, item in zip(rows, requests, items):
        dataset = row['dataset']
        check(row['candidate_id']==q['candidate_id']==row['sampling']['candidate_id']
              and row['sampling']['corpus']==dataset==item['condition']['dataset']
              and str(row['document_id'])==str(q['document_id'])
              and row['source_key']==q['cache_key']==item['item_id']
              and q['request_id']==q['original_request']['cache_key']
              and item['condition']['split']==q['split']=={'biored':'test','bc8':'bc8'}[dataset],
              'Pilot provenance or order mismatch')


def review_scope(source, finding, *, antecedents=()):
    """Assess span, annotated references and atom structure separately.

    An explicit antecedent must be an annotated span in the evidence. A
    referential link still needs independent review. Never expand a scope.
    """
    sentences = source['sentences']
    text = source['source']
    ids = finding.get('sentence_ids', [])
    check(ids and all(type(i) is int and 0 <= i < len(sentences) for i in ids)
          and len(set(ids)) == len(ids), 'Unknown or repeated sentence')
    selected = [sentences[i] for i in sorted(ids)]
    for i,s in zip(sorted(ids),selected):
        check(s['sentence_id'] == i and 0 <= s['start'] < s['end'] <= len(text)
              and s['quotation']==text[s['start']:s['end']], 'Source quotation changed')

    def inside(start, end):
        return any(s['start'] <= start < end <= s['end'] for s in selected)

    spans = set()
    for entity in source['entities']:
        for m in entity['mentions']:
            start, end = m['start'], m['end']
            if inside(start,end) and text[start:end]==m['text']:
                spans.add((entity['role'],start,end))
    for link in antecedents:
        check((link['role'],link['start'],link['end']) in spans and
              inside(link['reference_start'],link['reference_end']) and
              link['end'] <= link['reference_start'] and
              text[link['reference_start']:link['reference_end']]==link['reference'],
              'Unverified antecedent or referring span')
    atoms = []
    for atom in finding['atoms']:
        quote = atom.get('quote')
        located = bool(quote and inside(quote['start'],quote['end'])
                       and quote['sentence_id'] in ids and atom['in_scope']
                       and sentences[quote['sentence_id']]['start'] <= quote['start']
                       and quote['end'] <= sentences[quote['sentence_id']]['end']
                       and text[quote['start']:quote['end']] == atom['original']['text'])
        atoms.append(dict(in_scope=located, component=atom['original'].get('component'),
                          exact_span=quote, reference_issues=atom['issues'],
                          isolated_structure=atom['strict_isolated'], atomicity=None,
                          needs_clause_review=bool(quote and quote['whole_sentence'])))
    return dict(evidence=selected, cross_sentence=len(ids)>1, antecedents=list(antecedents),
                annotated_roles=sorted({m[0] for m in spans}), atoms=atoms, support=None,
                human_review=None, qualifiers=dict(negation=None,condition=None,certainty=None))
