"""Model-free frozen BioRED input validation, with caller-supplied populations.

The historical E0-E8 mapping contract is preserved; this does not approve a new
schema or model execution. Scientific assets and expected counts stay external.
"""
from collections import Counter
from schema_study.legacy.validation import mention_identity_reasons

class ValidationError(ValueError):
    pass

def unique(rows, key, label):
    result = {}
    for row in rows:
        value = row.get(key)
        if not value or value in result:
            raise ValidationError(label + ': missing or duplicate ' + key)
        result[value] = row
    return result

def validate_records(candidates, documents, entities, contexts, concepts, splits, exclusions, rules, *, expected_splits, validation_levels):
    """Full-population identity checks; detailed label/text checks only on development."""
    failures = Counter()
    candidates = list(candidates)
    by_id = unique(candidates, 'candidate_id', 'candidates')
    docs = unique(documents, 'document_id', 'documents')
    mentions = unique(entities, 'mention_id', 'entities')
    contexts = unique(contexts, 'candidate_id', 'contexts')
    split_map = unique(splits, 'document_id', 'splits')
    mapping = {}
    for row in concepts:
        if row.get('corpus') != 'biored':
            continue
        identity = str(row.get('concept_id') or '')
        if not identity or identity in mapping or not isinstance(row.get('displayed'), dict):
            raise ValidationError('Invalid or duplicate frozen concept mapping')
        mapping[identity] = row['displayed']
    if not mapping or not any('E8' in displayed for displayed in mapping.values()):
        failures['e8_definition_absent'] += 1
    if dict(Counter(r.get('split') for r in candidates)) != expected_splits:
        failures['candidate_split_counts'] += 1
    if set(contexts) != set(by_id):
        failures['context_population_missing_or_unexpected'] += len(set(contexts) ^ set(by_id))
    for row in candidates:
        doc = docs.get(row.get('document_id'))
        split = split_map.get(row.get('document_id'))
        if row.get('corpus') != 'biored' or not doc or not split or doc.get('split') != row.get('split') or split.get('split') != row.get('split'):
            failures['candidate_document_split_identity'] += 1
        context = contexts.get(row['candidate_id'])
        if context and (context.get('document_id') != row.get('document_id') or context.get('split') != row.get('split')):
            failures['context_identity'] += 1
    schema = rules['schema']
    fine_names = set(schema.fine_names.values())
    from urllib.parse import quote
    excluded_pairs = set()
    for row in exclusions:
        if row.get('split') != 'dev':
            continue
        if row.get('candidate_id'):
            excluded_pairs.add(row['candidate_id'])
        a, b = row.get('concept_id_1'), row.get('concept_id_2')
        if a and b:
            a, b = sorted([a, b])
            excluded_pairs.add(f"biored:{row['document_id']}:{quote(a, safe='')}:{quote(b, safe='')}")
    for candidate in candidates:
        if candidate.get('split') != 'dev':
            continue
        identity = candidate['candidate_id']
        args = sorted([str(candidate.get('argument_1_id') or ''), str(candidate.get('argument_2_id') or '')])
        expected_id = f"biored:{candidate['document_id']}:{quote(args[0], safe='')}:{quote(args[1], safe='')}"
        if identity != expected_id or not all(args) or args[0] == args[1]:
            failures['candidate_identity_rule'] += 1
        if candidate.get('included_in_scoring') is not True or identity in excluded_pairs:
            failures['excluded_candidate_in_dev_population'] += 1
        gold = candidate.get('gold_labels')
        if not isinstance(gold, list) or len(gold) > 1 or any(g not in fine_names for g in gold):
            failures['gold_label'] += 1
        elif candidate.get('gold_status') != ('unique' if gold else 'no_relation'):
            failures['gold_status'] += 1
        doc = docs.get(candidate.get('document_id'))
        context = contexts.get(identity)
        if not doc or not context:
            continue
        if doc.get('corpus') != 'biored' or not isinstance(doc.get('text'), str):
            failures['source_document'] += 1
            continue
        all_mentions = []
        mention_display, mention_text, mention_types = {}, {}, {}
        for side, role in ((1, 'H'), (2, 'T')):
            identifiers = candidate.get(f'mention_ids_{side}') or []
            if not identifiers:
                failures['candidate_without_mentions'] += 1
            for mid in identifiers:
                m = mentions.get(mid)
                if not m:
                    failures['mention_missing'] += 1
                    continue
                start, end = m.get('char_start'), m.get('char_end')
                if mention_identity_reasons(m, candidate, side, docs, split_map):
                    failures['mention_identity'] += 1
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(doc['text']) or doc['text'][start:end] != m.get('text'):
                    failures['mention_offsets'] += 1
                    continue
                displayed = mapping.get(str(m.get('concept_id')), {})
                mention_display[mid] = displayed
                mention_text[mid] = m['text']
                mention_types[mid] = m['entity_type']
                all_mentions.append(rules['inputs'].MentionView(mid, start, end, role, m['entity_type'], displayed_by_level=displayed))
        reasons = rules['acceptance'].assess_context_record(context, validation_levels)
        for reason in reasons:
            failures['context:' + reason.split(':')[0]] += 1
        for reason in rules['acceptance'].type_marker_reasons(context, mention_display, mention_text, levels=validation_levels, mention_types=mention_types):
            failures['type:' + reason.split(':')[0]] += 1
        fragments = context.get('fragments') or []
        valid = True
        spans = []
        for f in fragments:
            start, end = f.get('char_start'), f.get('char_end')
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(doc['text']):
                valid = False
                break
            spans.append((start, end))
        if not valid or not spans or any(spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1)):
            failures['source_fragment_offsets'] += 1
            continue
        # Re-render frozen spans only; never select, expand, shorten or retokenise a window.
        rendered = rules['inputs']._render_views(doc['text'], spans, all_mentions, {level: {} for level in validation_levels})
        for level in validation_levels:
            if rendered[level] != (context.get('views') or {}).get(level):
                failures['source_or_display_mismatch:' + level] += 1
        actual_marked = {m.mention_id for m in all_mentions if any(m.start >= a and m.end <= b for a, b in spans)}
        if set(context.get('marked_mention_ids') or []) != actual_marked:
            failures['marked_mention_identity'] += 1
    return {'passed': not failures, 'failures': dict(failures), 'candidate_count': len(candidates),
            'development_count': sum(r.get('split') == 'dev' for r in candidates),
            'context_count': len(contexts), 'mapping_concepts': len(mapping),
            'scope': 'all-split identity coverage; development-only gold, text and requested entity levels',
            'validated_entity_levels': list(validation_levels),
            'token_lengths': 'recorded lengths checked; tokenizer not loaded or recomputed',
            'execution_authorized': False}
