"""Synthetic scientific boundary checks. No inference or scheduler."""
import copy
import json
import unittest
from pathlib import Path
from schema_study.source_grounded.diagnostics import contrast_manifest
from schema_study.source_grounded.measure import contexts, plan_finding, unique_requests, describe, coverage
from schema_study.source_grounded.pilot import (STRATA, CONDITIONS, sample, stratum,
    remaining_batches, check_sampling)
from schema_study.semantics.semantic_evaluation import stable_hash


class Sampling(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(dataset=d,document_id=d+str(i)+s,candidate_id=s+d+str(i),
                        stratum=s,features=dict(size=i%3))
                   for d in ['biored','bc8'] for s in STRATA.values() for i in range(8)]

    def test_stable(self):
        a, b=sample(self.rows)
        self.assertEqual((a,b),sample(self.rows[::-1]))
        self.assertEqual(len(b),48)
        self.assertTrue(all(sum(x['dataset']+'/'+x['stratum']==k for x in b)==6 for k in a))

    def test_replacement_forbidden(self):
        with self.assertRaises(ValueError):
            sample(self.rows[3:])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            sample(self.rows+self.rows)

    def test_bad_weight(self):
        with self.assertRaises(ValueError):
            check_sampling(dict(candidate_id='i',dataset='bc8',sampling=dict(candidate_id='i',
                  corpus='bc8',inclusion_probability=.25,sampling_weight=1)))

    def test_no_invalid_miss(self):
        data={k:dict(gold=dict(relations=['r']),status='valid_negative') for k in CONDITIONS}
        self.assertEqual(stratum(data),'neither')
        data['C.P3']['status']='unavailable'
        with self.assertRaises(ValueError):
            stratum(data)

    def test_resume_excludes_every_attempt(self):
        rows=[dict(cache_key=str(i)) for i in range(7)]
        proofs={str(i):dict(input=stable_hash(rows[i]), state=s) for i,s in
                enumerate(['pending','running','failed','unavailable','complete','interrupted'])}
        self.assertEqual(remaining_batches(rows,proofs),[['6']])
        rows[2]['other']=1
        with self.assertRaises(ValueError):
            remaining_batches(rows,proofs)

    def test_synthetic_diagnostics(self):
        cfg=json.loads((Path(__file__).resolve().parents[2]/'configs/semantic_evaluation/contrasts.json').read_text())
        manifest=contrast_manifest(cfg,{})
        self.assertFalse(manifest['plan']['execution_enabled'])
        self.assertEqual(len(manifest['rows']),48)
        self.assertEqual(len({x['case'] for x in manifest['rows']}),12)


class Measures(unittest.TestCase):
    def setUp(self):
        raw='A may not bind B.'
        self.source=dict(source=raw,sentences=[dict(start=0,end=len(raw),quotation=raw)],
              entities=[dict(role=x.lower(),mentions=[dict(start=raw.index(x),end=raw.index(x)+1,text=x)]) for x in 'AB'])
        atom=dict(component='relation',text=raw,sentence_ids=[0],source_available=True,
                  entity_mentions=[dict(start=raw.index(x),end=raw.index(x)+1,text=x,alias=x) for x in 'AB'],
                  masked=dict(status='available',masked_text='<ENTITY_A> may not bind <ENTITY_B>.'))
        self.f=dict(spans=[[0,len(raw)]],quotations=[raw],sentence_ids=[0],finding_id='f',atoms=[atom])
        self.view=dict(named=dict(text='A binds B.',status='verbalised'),
                       masked=dict(text='Entity A binds Entity B.',status='verbalised',
                                   category_statements=[],relations=[dict(text='Entity A binds Entity B.')]),
                       propositions=[dict(atom_id='r',text='A binds B.',component='relation')])

    def plan(self):
        return plan_finding(self.source,self.f,self.view,eligible=True)

    def test_direction(self):
        rows=self.plan()
        self.assertEqual(len(unique_requests(rows*2)),4)
        for r in rows:
            q=r['request']
            self.assertIn('may not',q['premise' if r['direction']=='support' else 'hypothesis'])
        with self.assertRaises(ValueError):
            describe(rows*2,{})

    def test_unapproved(self):
        with self.assertRaises(ValueError):
            plan_finding(self.source,self.f,self.view,eligible=False)

    def test_no_named_fallback(self):
        self.source['entities'][0]['mentions']=[]
        self.f['atoms'][0]['masked']=dict(status='unavailable')
        for r in self.plan():
            self.assertEqual(r['request'] is None,r['variant']=='masked')

    def test_wrong_quote(self):
        self.f['quotations'][0]='B.'
        with self.assertRaises(ValueError):
            self.plan()

    def test_bad_scope(self):
        self.f['atoms'][0]['sentence_ids']=[1]
        with self.assertRaises(ValueError):
            self.plan()

    def test_partial_mask(self):
        a=self.f['atoms'][0]
        a['text']+=' B'
        a['masked']['masked_text']+=' B'
        reverse=[x for x in self.plan() if x['direction']=='completeness' and x['variant']=='masked']
        self.assertIsNone(reverse[0]['request'])

    def test_false_mask(self):
        self.f['atoms'][0]['masked']['masked_text']='incorrect'
        with self.assertRaises(ValueError):
            self.plan()

    def test_no_duplicate_atom(self):
        self.f['atoms']*=2
        with self.assertRaises(ValueError):
            self.plan()

    def test_missing_not_neutral(self):
        rows=self.plan()
        _,m=describe(rows,{})
        self.assertTrue(all(x['evaluable_ratio'] is None and x['counts']=={'unavailable':1} for x in m))

    def test_probability_links(self):
        rows=self.plan()
        scores={k:dict(status='assessable',cache_key=k,entailment=.04,neutral=.9,contradiction=.06)
                for k in unique_requests(rows)}
        labels,m=describe(rows,scores)
        self.assertTrue(all(x['label']=='neutral' for x in labels))
        self.assertEqual(m[0]['entailed'],0)

    def test_repeated_render(self):
        self.view['propositions']*=2
        self.view['masked']['relations']*=2
        self.assertEqual(len(self.plan()),4)


class Denominators(unittest.TestCase):
    def setUp(self):
        self.a=dict(corpus='bc8',condition='one',candidate='x',finding='f',weight=2,N=4,K=3,unknown=0,status='positive')
        self.b=dict(self.a,candidate='y',weight=1,N=2,K=None,unknown=None,status='miss')

    def test_different_ratios(self):
        v=coverage([self.a,self.b],design='reference')
        self.assertEqual((v['overall'],v['conditional_completeness']),(.6,.75))
        self.assertEqual(coverage([self.a,self.b],design='balanced_pilot')['overall'],.5)

    def test_unknown_judgment(self):
        v=coverage([dict(self.a,unknown=1),self.b],design='reference')
        self.assertIsNone(v['overall'])
        self.assertEqual(v['known_bounds'],[.6,.8])

    def test_unknown_source(self):
        self.assertIsNone(coverage([self.a,dict(self.b,N=None)],design='reference')['overall'])

    def test_invalid_not_miss(self):
        v=coverage([self.a,dict(self.b,status='invalid')],design='reference')
        self.assertIsNone(v['overall'])
        self.assertEqual(v['unknown_atoms'],2)

    def test_multiple_findings(self):
        v=coverage([self.a,dict(self.a,finding='other',N=1,K=0)],design='reference')
        self.assertEqual(v['overall'],.6)
        with self.assertRaises(ValueError):
            coverage([self.a,self.a],design='reference')
        with self.assertRaises(ValueError):
            coverage([self.a,dict(self.a,finding='other',weight=3)],design='reference')
