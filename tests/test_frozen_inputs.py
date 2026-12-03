"""Synthetic integration regressions for the migrated frozen-input validator."""

import copy, unittest

from schema_study import frozen_inputs as validation, inputs, input_acceptance

from schema_study.legacy.validation import mention_identity_reasons

LEVELS=tuple(f"E{i}" for i in range(9))

class SyntheticSchema:
    """One invented label for glue tests only. Not a BioRED schema substitute."""
    fine_names = {'SYNTHETIC_BIND': 'SYNTHETIC_Bind'}
    def level_labels(self, level):
        name = 'SYNTHETIC_Any' if level == 'P1' else 'SYNTHETIC_Bind'
        return [types.SimpleNamespace(display_name=name, members=('SYNTHETIC_BIND',))]

def records(rules):
    candidates, documents, entities, contexts, concepts, splits = [], [], [], [], [], []
    for n in (1, 2):
        did = f'SYNTHETIC-D{n}'
        ids = [f'SYNTHETIC-C{n}', f'SYNTHETIC-G{n}']
        cid = f'biored:{did}:{ids[0]}:{ids[1]}'
        text = 'A binds B.'
        mentions = []
        mid = []
        for i, (start, end, native, role) in enumerate([(0, 1, 'ChemicalEntity', 'H'), (8, 9, 'GeneOrGeneProduct', 'T')]):
            mention = f'{did}:SYNTHETIC-M{i}'
            mid.append(mention)
            displayed = {'E0': None, 'E2': native, 'E8': 'SYNTHETIC_Subclass_' + str(i)}
            concepts.append({'synthetic': True, 'corpus': 'biored', 'concept_id': ids[i], 'displayed': displayed})
            entities.append({'mention_id': mention, 'document_id': did, 'split': 'dev', 'concept_id': ids[i], 'entity_type': native,
                             'char_start': start, 'char_end': end, 'text': text[start:end]})
            mentions.append(rules['inputs'].MentionView(mention, start, end, role, native, displayed_by_level=displayed))
        documents.append({'synthetic': True, 'document_id': did, 'corpus': 'biored', 'split': 'dev', 'text': text})
        candidates.append({'synthetic': True, 'candidate_id': cid, 'document_id': did, 'corpus': 'biored', 'split': 'dev',
                           'argument_1_id': ids[0], 'argument_2_id': ids[1], 'argument_1_type': 'ChemicalEntity', 'argument_2_type': 'GeneOrGeneProduct',
                           'mention_ids_1': [mid[0]], 'mention_ids_2': [mid[1]], 'gold_labels': ['SYNTHETIC_Bind'],
                           'gold_status': 'unique', 'included_in_scoring': True})
        views = rules['inputs']._render_views(text, [(0, len(text))], mentions, {e: {} for e in LEVELS})
        contexts.append({'candidate_id': cid, 'document_id': did, 'split': 'dev', 'views': views,
                         'encoded_length_by_view': {e: 20 for e in LEVELS}, 'anchor_mention_ids': mid, 'marked_mention_ids': mid,
                         'fragments': [{'char_start': 0, 'char_end': len(text)}]})
        splits.append({'document_id': did, 'split': 'dev'})
    return candidates, documents, entities, contexts, concepts, splits, []

class InputTests(unittest.TestCase):
    rules={"inputs":inputs,"acceptance":input_acceptance,"schema":SyntheticSchema()}
    def validate(self):
        return validation.validate_records(*self.data,self.rules,expected_splits={"dev":2},validation_levels=LEVELS)
    def setUp(self):
        self.data = list(records(self.rules))
    def test_synthetic_frozen_records_pass(self):
        self.assertTrue(self.validate()['passed'])
    def test_duplicate_candidate_rejected(self):
        self.data[0].append(dict(self.data[0][0]))
        with self.assertRaises(validation.ValidationError): self.validate()
    def test_missing_context(self):
        self.data[3].pop()
        self.assertFalse(self.validate()['passed'])
    def test_wrong_split(self):
        self.data[3][0]['split'] = 'test'
        self.assertFalse(self.validate()['passed'])
    def test_illegal_gold(self):
        self.data[0][0]['gold_labels'] = ['SYNTHETIC_Unknown']
        self.assertFalse(self.validate()['passed'])
    def test_excluded_candidate(self):
        self.data[6].append({'split': 'dev', 'candidate_id': self.data[0][0]['candidate_id']})
        self.assertFalse(self.validate()['passed'])
    def test_entity_identity_mismatch(self):
        self.data[2][0]['concept_id'] = 'SYNTHETIC_WRONG'
        self.assertFalse(self.validate()['passed'])
    def test_missing_e8_definition(self):
        for row in self.data[4]: row['displayed'].pop('E8')
        self.assertFalse(self.validate()['passed'])
    def test_window_text_mutation(self):
        for e in LEVELS:
            self.data[3][0]['views'][e] += ' unsupported addition'
        self.assertFalse(self.validate()['passed'])
    def test_type_mismatch(self):
        self.data[3][0]['views']['E8'] = self.data[3][0]['views']['E2']
        self.assertFalse(self.validate()['passed'])
    def test_recorded_length_required(self):
        self.data[3][0]['encoded_length_by_view'].pop('E8')
        self.assertFalse(self.validate()['passed'])

class MentionSplitTests(InputTests):
    def setUp(self):
        self.data=list(records(self.rules))
        for r in self.data[2]:r.pop("split")
    def test_historical_entity_schema_without_split_passes_without_mutation(self):
        before=copy.deepcopy(self.data)
        self.assertTrue(self.validate()['passed']);self.assertEqual(self.data,before)
    def test_conflicting_explicit_split_rejected(self):
        self.data[2][0]['split']='test';self.assertIn('mention_identity',self.validate()['failures'])
    def test_explicit_null_split_rejected(self):
        self.data[2][0]['split']=None;self.assertIn('mention_identity',self.validate()['failures'])
    def test_document_split_conflict_still_rejected(self):
        self.data[1][0]['split']='test';self.assertIn('mention_identity',self.validate()['failures'])
    def test_split_table_conflict_still_rejected(self):
        self.data[5][0]['split']='test';self.assertIn('mention_identity',self.validate()['failures'])
    def test_foreign_document_still_rejected(self):
        self.data[2][0]['document_id']=self.data[1][1]['document_id'];self.assertIn('mention_identity',self.validate()['failures'])
    def test_wrong_concept_still_rejected(self):
        self.data[2][0]['concept_id']='SYNTHETIC_WRONG';self.assertIn('mention_identity',self.validate()['failures'])
    def test_wrong_native_type_still_rejected(self):
        self.data[2][0]['entity_type']='SYNTHETIC_WRONG';self.assertIn('mention_identity',self.validate()['failures'])
    def test_missing_authoritative_split_rejected(self):
        self.data[5].pop(0);self.assertIn('mention_identity',self.validate()['failures'])
