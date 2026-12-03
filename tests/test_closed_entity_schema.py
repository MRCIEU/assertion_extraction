"""Synthetic train-only closed partition checks."""
import unittest
from schema_study.representation.closed_entity_schema import *

def prop(name):return {'relation':'class','terms':[name],'names':[name]}
def rec(k,name,split='train'):return {'key':k,'split':split,'proposals':[{'relation':'native','terms':['CellLine'],'names':['CellLine']},prop(name)]}
class ClosedTest(unittest.TestCase):
    def test_closed_unseen_and_deterministic(self):
        defs={ 'class|'+x:{'name':x,'definition':'Synthetic category '+x,'resource':'synthetic','term':x} for x in ('A','B')}
        rows=[rec('one','A'),rec('two','B'),rec('three','unmapped')]
        a=fit_local(rows,defs,'CellLine');b=fit_local(rows[::-1],defs,'CellLine')
        self.assertEqual(a,b)
        known,_=map_local(a,rec('new','A')['proposals'],1)
        self.assertFalse(a['levels'][1]['categories'][known]['residual'])
        unknown,status=map_local(a,rec('new','C')['proposals'],1)
        self.assertTrue(a['levels'][1]['categories'][unknown]['residual']);self.assertEqual(status,'mapped_category_outside_frozen_vocabulary')
        for cid,c in a['levels'][1]['categories'].items():self.assertEqual(c['parent_id'],'native:CellLine')
        with self.assertRaises(ValueError):fit_local([rec('dev','A','dev')],defs,'CellLine')
    def test_ambiguous_facets_are_residual(self):
        rows=[rec('one','A'),rec('two','B')];rows[1]['proposals'][1]['terms']=['B','C']
        defs={'class|A':{'name':'A','definition':'Synthetic A','resource':'synthetic','term':'A'}}
        a=fit_local(rows,defs,'CellLine');cid,status=map_local(a,rows[1]['proposals'],1)
        self.assertTrue(a['levels'][1]['categories'][cid]['residual'])

    def test_ancestor_is_not_an_ordinary_sibling(self):
        defs={'class|A':{'name':'A','definition':'Synthetic broad','resource':'synthetic','term':'A'},'class|B':{'name':'B','definition':'Synthetic narrow','resource':'synthetic','term':'B','ancestors':['A']}}
        a=fit_local([rec('one','A'),rec('two','B')],defs,'CellLine')
        cid,_=map_local(a,rec('one','A')['proposals'],1)
        self.assertTrue(a['levels'][1]['categories'][cid]['residual'])
        self.assertNotIn('CellLine — A',[c['label'] for c in a['levels'][1]['categories'].values()])

    def test_anchor_membership_is_explicit(self):
        levels=global_levels({},[],[])
        self.assertEqual(set(levels[0]['categories'][0]['membership_rule']['native_types']),set(NATIVES))
        molecular=next(c for c in levels[1]['categories'] if c['label']=='Molecular_Entity')
        self.assertEqual(set(molecular['membership_rule']['native_types']),{'ChemicalEntity','GeneOrGeneProduct','SequenceVariant'})
