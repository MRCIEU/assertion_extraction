"""Synthetic source parsing and leakage tests; run in CPU data environment."""
import unittest
from pathlib import Path
from schema_study.datasets.data import parse_pubtator,apply_separator
from schema_study.representation.schemas import load_schema
from schema_study.datasets.joint_preparation import prepare_document
from schema_study.design.joint_contract import render_messages
class PreparationTest(unittest.TestCase):
    def test_source_order_and_gold_blind_input(self):
        text='syn|t|Drug disease\nsyn|a|Text.\nsyn\t0\t4\tDrug\tChemicalEntity\tZ\nsyn\t5\t12\tdisease\tDiseaseOrPhenotypicFeature\tA\nsyn\tAssociation\tZ\tA\n'
        schema=load_schema(Path(__file__).resolve().parents[1]/'configs/schemas/biored.yaml')
        d=apply_separator(parse_pubtator(text),' ')[0];c,_,_,counts=prepare_document(d,schema,'synthetic','train')
        self.assertEqual(c[0]['entity_a_id'],'Z');self.assertNotIn('ChemicalEntity',c[0]['marked_source'])
        d['relations']=[];negative,_,_,_=prepare_document(d,schema,'synthetic','train')
        self.assertEqual(c[0]['marked_source'],negative[0]['marked_source']);self.assertEqual(negative[0]['gold_fine_relations'],[])
        self.assertEqual(counts['all_distinct_usable_pairs'],1)
    def test_out_of_scope_not_negative(self):
        text='syn|t|Cell organism\nsyn|a|Text.\nsyn\t0\t4\tCell\tCellLine\tX\nsyn\t5\t13\torganism\tOrganismTaxon\tY\n'
        schema=load_schema(Path(__file__).resolve().parents[1]/'configs/schemas/biored.yaml')
        c,_,_,counts=prepare_document(apply_separator(parse_pubtator(text),' ')[0],schema,'synthetic','train')
        self.assertEqual(c,[]);self.assertEqual(counts['out_of_scope_pairs'],1)

    def test_composite_alias_cannot_identify_a_target_against_third_entity(self):
        text='syn|t|Drug disease\nsyn|a|Text.\nsyn\t0\t4\tDrug\tChemicalEntity\tX,Y\nsyn\t5\t12\tdisease\tDiseaseOrPhenotypicFeature\tD\n'
        schema=load_schema(Path(__file__).resolve().parents[1]/'configs/schemas/biored.yaml')
        c,_,excluded,counts=prepare_document(apply_separator(parse_pubtator(text),' ')[0],schema,'synthetic','train')
        self.assertEqual(c,[]);self.assertEqual(counts['ambiguous_mention_entities'],2)
        self.assertEqual(sum(x['reason']=='ambiguous_target_mention_signature' for x in excluded),3)
