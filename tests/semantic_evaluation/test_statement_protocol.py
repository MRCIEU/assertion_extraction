"""Synthetic engineering fixtures. These tests provide no biomedical evidence."""
import contextlib
import copy
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from schema_study.source_grounded import statement_protocol as protocol
from schema_study.source_grounded.paired_semantics import (
    score, summarise, paired, preflight, release, diagnostic_summary, estimate)
from schema_study.source_grounded.statement_analysis import (
    inventories, derive, analyse, controls, report, blind_review)
from schema_study.source_grounded.evidence_runtime import row_for, classify, EvidenceBinding, protocol as contract
from schema_study.source_grounded.diagnostics import contrast_manifest
from schema_study.execution.bp1_smoke import timing_identity

ROOT=Path(__file__).resolve().parents[2]


class Tokenizer:
    chat_template='synthetic'
    pad_token_id=0
    eos_token_id=1

    def apply_chat_template(self, messages, tokenize, **kw):
        assert not kw['enable_thinking']
        x=json.dumps(messages)
        return self.encode(x) if tokenize else x

    def encode(self,text,**kw):
        return list(text.encode())


def content():
    source='Luro may not activate Nemi. Additional context.'
    return dict(source=source,entities=[dict(role=k,identity=k,mentions=[dict(
                start=source.index(n),end=source.index(n)+len(n),text=n)])for k,n in [('a','Luro'),('b','Nemi')]],
                sentences=[dict(sentence_id=i,start=source.index(s),end=source.index(s)+len(s),quotation=s)
                           for i,s in enumerate(source.split(' Additional')[:1]+['Additional context.'])])


def raw(units=None):
    units=units if units is not None else [dict(id='s1',text='[A] may not activate [B].',sentence_ids=[0])]
    return json.dumps(dict(status='located',complete=True,statements=units))


def audit(text='[A] may not activate [B].',**kw):
    unit=dict(id='s1',text=text,sentence_ids=[0])
    unit.update(kw)
    return protocol.parse_source(content(),raw([unit]),True)


def schema():
    return dict(schema_id='synthetic',predicate_source_sha256='synthetic',
        levels=[dict(level_id=e,categories=[dict(category_id=e,label='marker',definition='marker')])
                for e in ('E0','E2')],
        predicate_levels=[dict(level_id=p,categories=[
            dict(label='general',fine_members=['Association','Bind'],definition='general',category_id='all')]
            if p=='P0' else [dict(label=k,fine_members=[k],definition=k,category_id=k)
                            for k in ('Association','Bind')])for p in ('P0','P3')])


class Evidence(unittest.TestCase):
    def test_valid(self):
        value=audit()
        self.assertEqual(value['N'],1)
        self.assertEqual(value['fidelity'],'unverified')
        self.assertIsNone(value['human_review'])
        self.assertEqual(value['records'][0]['evidence'][0]['masked'],'[A] may not activate [B].')

    def test_syntax(self):
        for x in ('{','[]','{"status":"x","status":"y"}',raw([])):
            self.assertFalse(protocol.parse_source(content(),x,True)['eligible'])
        self.assertFalse(protocol.parse_source(content(),raw(),False)['eligible'])

    def test_bad_identifiers(self):
        for x in ([],[0,0],[True],[2],[-1]):
            self.assertIsNone(audit(sentence_ids=x)['N'])
        for x in ('s2','',None):
            self.assertFalse(audit(id=x)['eligible'])

    def test_partial(self):
        x=json.loads(raw())['statements'][0]
        for other in (x,dict(x,id='s2'),dict(x,id='s2',sentence_ids=[4]),{}):
            v=protocol.parse_source(content(),raw([x,other]),True)
            self.assertEqual(len(v['records']),2)
            self.assertIsNone(v['N'])

    def test_scope(self):
        self.assertFalse(audit(sentence_ids=[1])['eligible'])
        self.assertTrue(audit(sentence_ids=[0,1])['eligible'])

    def test_substitution(self):
        for x in ['[A] may not activate [C]','[A] may not activate [A]',
                  '[A] may not activate [B] or Luro','It may not activate [A] or [B]']:
            self.assertIsNone(audit(x)['N'])

    def test_qualifiers(self):
        self.assertIn('negation',audit('[A] may activate [B]')['flags'])
        self.assertIn('qualification',audit('[A] does not activate [B]')['flags'])

    def test_role_inversion(self):
        self.assertIn('target_substitution',audit('[B] may not activate [A].')['flags'])

    def test_bad_mask(self):
        for k in ('start','end'):
            c=content()
            c['entities'][0]['mentions'][0][k]+=1
            self.assertRaises(ValueError,protocol.indexed,c)
        c=content()
        c['entities'][1]['mentions']=c['entities'][0]['mentions']
        self.assertRaises(ValueError,protocol.indexed,c)

    def test_propositions(self):
        gold=dict(entity_a_type='marker',entity_b_type='marker',relations=['Association','Bind'])
        fine=protocol.propositions(gold,schema(),'E2/P3')
        coarse=protocol.propositions(gold,schema(),'E0/P3')
        self.assertEqual((len(fine),len(coarse)),(4,2))
        q=protocol.directions(audit(),coarse)
        self.assertNotIn('activate',q['completeness']['premise'])
        self.assertNotIn('Luro',q['support']['premise'])

    def test_identity(self):
        body=dict(premise='a',items={'p1':'b'})
        x=protocol.bind('diagnostic',body,'m',Tokenizer())
        self.assertEqual(timing_identity(row_for(x,'diagnostics',Tokenizer(),'m',4096))['method'],'diagnostic')
        self.assertRaises(ValueError,row_for,x,'diagnostics',Tokenizer(),'other',4096)
        self.assertRaises(ValueError,protocol.bind,'support',body,'m',Tokenizer(),limit=10)
        alt=[protocol.bind('diagnostic',body,'m',Tokenizer(),variant='named'),
             protocol.bind('support',body,'m',Tokenizer())]
        with patch.object(protocol,'VERSION','other'):
            alt.append(protocol.bind('diagnostic',body,'m',Tokenizer()))
        self.assertTrue(all(q['cache_key']!=x['cache_key'] for q in alt))

    def test_unknown(self):
        body=dict(premise='a',items={'p1':'b'})
        for s in ('{}','{"p1":"positive"}','{"p1":"neutral","p1":"neutral"}','{"p2":"neutral"}'):
            self.assertEqual(protocol.judge('support',body,s,True),{'p1':'unassessable'})
        self.assertEqual(protocol.judge('completeness',body,'{}',True),{'p1':'unknown'})

    def test_fixed_denominator(self):
        inv=audit()
        p={'p1':dict(kind='relation')}
        pos=score('x','d','a','positive',inv,p,{}, {})
        self.assertEqual(summarise([pos])['known_bounds'],[0,1])
        self.assertIsNone(pos['completeness'])
        miss=score('x','d','a','miss',inv,{}, {}, {})
        self.assertEqual(summarise([miss])['known_bounds'],[0,0])
        self.assertIsNone(miss['support'])
        self.assertIsNone(summarise([score('x','d','a','miss',audit('missing'),{}, {}, {})])['overall'])
        self.assertRaises(ValueError,score,'x','d','a','positive',dict(inv,N=2),p,{}, {})
        self.assertRaises(ValueError,paired,[dict(pos,inventory_id=1)],[dict(miss,inventory_id=2)])

    def test_full_controls(self):
        cases=[]
        for i in range(8):
            cases.append(dict(group='difficult' if i<4 else 'shared',candidate_id=str(i),source_key=str(i),
                              content=content(),certainty=[None,None],split='train',corpus='biored',
                              gold=dict(entity_a_type='marker',entity_b_type='marker',
                                        relations=[] if i<3 else ['Association'])))
        rs={str(i):dict(raw=raw(),finish_reason='eos',request_elapsed_seconds=1,completion_tokens=20)
            for i in range(8)}
        inv=inventories(cases,rs)
        qs,links=derive(cases,schema(),inv,'m',Tokenizer(),'controls_judge')
        self.assertEqual(len(links),16)
        self.assertEqual(len(qs),20)
        replies={q['cache_key']:dict(raw=json.dumps(dict.fromkeys(q['body']['items'],
                 'covered' if q['protocol']['kind']=='completeness' else 'entailment')),
                 finish_reason='eos') for q in qs}
        result=controls(cases,inv,analyse(inv,links,qs,replies))
        self.assertEqual(sum(x['usable']for x in result),5)

    def test_stratum(self):
        cases=[]
        rows=[]
        inv={'rows':{}}
        for i in range(48):
            corpus='biored' if i<24 else 'bc8'
            cases.append(dict(candidate_id=i,corpus=corpus,stratum=['both','P0_only','P3_only','neither'][i%4],
                              content=content()))
            inv['rows'][i]=audit()
            for j,k in enumerate(['E2/P0','E2/P3','E0/P3']):
                status='positive' if i%4 in (0,j+1) else 'miss'
                r=score(i,corpus,k,status,audit(),dict(p1=dict(kind='relation')),
                        {'p1':'entailment'},{'s1':'uncovered'})
                rows.append(dict(r,inventory_id=i,forward={}))
        self.assertEqual(report(cases,rows)['bc8']['primary']['both']['n'],6)
        blind,key=blind_review(cases,inv,rows)
        self.assertEqual(len(blind),12)
        self.assertNotIn('results',blind[0])
        cases[0]['stratum']='wrong'
        self.assertRaises(ValueError,report,cases,rows)


class Admission(unittest.TestCase):
    def setUp(self):
        self.scope=dict(start='2026-12-01T00:00:00+00:00',end='2026-12-03T00:00:00+00:00',
                        institution=True,owner=True,priority=True,ledger_ok=True,unique=True,
                        uncommitted_seconds=14400)
        self.now=datetime(2026,12,2,tzinfo=timezone.utc)
        self.finished=dict(state='settled',stage='diagnostics',job='12',requested=600,actual=100,accepted=True)

    def test_budget(self):
        self.assertEqual(preflight('diagnostics',[],self.scope,self.now),600)
        for d in [dict(uncommitted_seconds=599),dict(institution=False),dict(priority=False),dict(unique=False)]:
            self.assertRaises(ValueError,preflight,'diagnostics',[],dict(self.scope,**d),self.now)

    def test_expired(self):
        self.assertRaises(ValueError,preflight,'diagnostics',[],self.scope,self.now.replace(day=4))

    def test_dedup(self):
        for state in ('settled','unknown','pending','failed'):
            self.assertRaises(ValueError,preflight,'diagnostics',[dict(self.finished,state=state)],self.scope,self.now)
        self.assertEqual(preflight('controls_source',[self.finished],self.scope,self.now),1500)
        self.assertRaises(ValueError,preflight,'pilot_source',[self.finished],self.scope,self.now)

    def test_gate(self):
        diag=dict(unavailable=0,agreement=29,matrix={'neutral':{'neutral':8}},causal_errors=1)
        controls=[dict(case=i,group='difficult' if i<4 else 'shared',terminal=True,usable=i>=2,
                       flags=[],both_zero=False) for i in range(8)]
        settings=dict.fromkeys(['identity','no_truncation','no_leakage','no_duplicate','tests',
                                'protocol','priority','authority','receipt_integrity','no_context_promotion',
                                'no_systematic_identity_or_qualifier_loss'],True)
        measured=dict(startup=120,validation=10,persistence=5,generated=40,generation_seconds=1,
                      requests=2,input_stress_ratio=1)
        costs=estimate(dict(source=measured,judge=measured),48,96)
        self.assertTrue(release(diag,controls,settings,costs)['passed'])
        controls[2]['usable']=False
        self.assertFalse(release(diag,controls,settings,costs)['passed'])
        self.assertFalse(release(dict(diag,causal_errors=2),controls,settings,costs)['checks']['causality'])

    def test_diagnostics(self):
        rows=contrast_manifest(json.loads((ROOT/'configs/semantic_evaluation/contrasts.json').read_text()),{})['rows']
        d=diagnostic_summary(rows,[x['expectation'] or 'unassessable' for x in rows])
        self.assertEqual((d['agreement'],len(d['open']),d['unavailable']),(42,6,6))
        self.assertRaises(ValueError,diagnostic_summary,rows[:-1],['neutral']*47)

    def test_allocation_and_receipt(self):
        from tempfile import TemporaryDirectory
        from schema_study.semantics.semantic_runtime import verify_results
        from schema_study.source_grounded.statement_analysis import audit_records
        from schema_study.source_grounded.evidence_runtime import stable_hash
        b=object.__new__(EvidenceBinding)
        b.claimed=b.assets_validated=b.allocation_validated=True
        stage='diagnostics'
        tok=b.tokenizer=Tokenizer()
        model=dict(revision=protocol.REVISION,precision='bf16',seed=13,enable_thinking=False,
                   quantization='none',local_files_only=True,model_id='Qwen/Qwen3-8B')
        b.refs=dict(model=model,tokenizer=dict(identity='tok'),environment={},approval=dict(semantic_acceptance='g'))
        qs=[protocol.bind('diagnostic',dict(premise=str(i),items={'p1':'x'}),stable_hash(model),tok) for i in range(48)]
        b.task=dict(source_acceptance='g',stage=stage,protocol=contract(stage),rows='input',population_id='f')
        b.schema=dict.fromkeys(('schema_id','predicate_source_sha256'),'not_applicable_pair_semantics')
        b.plan=dict(repository_commit='c',mode='inference',execution_id='record',
                    resources=dict(walltime_seconds=600,min_gpu_memory_mib=23000,gpus=1,gres='gpu:rtx_3090:1'),
                    decoding=dict(temperature=0,max_new_tokens=32,enable_thinking=False),
                    limits=dict(max_requests=48,max_new_tokens=32,max_total_output_tokens=1536,
                    micro_batch_size=1,max_sequence_tokens=4096,max_total_input_tokens=100000))
        b.proposal=dict(unit_ids=['u'],walltime_seconds=600)
        b.proposal['identity']=b.expected_identity()
        items=[dict(item_id=q['cache_key'],input_sha256=q['input_ids_sha256'],input_tokens=q['input_tokens'],
               target_tokens=0,output_tokens_max=32,condition=dict(entity='not_applicable',predicate='not_applicable',
               dataset='synthetic',split='diagnostic',setting='zero_shot')) for q in qs]
        b.workload=dict(semantic_acceptance='g',units=[dict(unit_id='u',items=items)])
        spec=dict(requests='input',population='f',contexts=[['synthetic','diagnostic']]*48)
        files=dict(g=dict(spec,stage=stage,complete=True,version=protocol.VERSION,package='pkg'),
                   pkg=dict(commit='c',protocol=protocol.VERSION,contracts={stage:contract(stage)},
                            enabled=False,verified_inputs={stage:'spec'},inputs='parts'),
                   parts=dict(model='model',tokenizer='tokenizer'),model=model,tokenizer=b.refs['tokenizer'],
                   spec=spec,input=qs)
        with patch('schema_study.source_grounded.evidence_runtime.read_bound',side_effect=files.__getitem__):
            rows=b.prepare_task()
            items[0]['output_tokens_max']=33
            self.assertRaises(ValueError,b.prepare_task)
        with TemporaryDirectory() as td:
            path=Path(td)/'predictions.PRIVATE.jsonl'
            raw='{"p1":"neutral"}'
            with path.open('x') as f:
                for r in rows:
                    record=dict(b.prediction_metadata(r),**classify(r,raw,True),raw=raw,finish_reason='eos',
                                execution_status='completed',prompt_tokens=r['input_tokens'],
                                generated_ids=[1],completion_tokens=1)
                    f.write(json.dumps(record)+'\n')
            b.seal_results(td,rows)
            receipt=verify_results(td,b.proposal['identity'])
            self.assertEqual(len(audit_records(qs,receipt)),48)
            self.assertRaises(FileExistsError,b.seal_results,td,rows)
            path.write_text('changed')
            self.assertRaises(ValueError,verify_results,td,b.proposal['identity'])

    def test_cli(self):
        with patch.object(sys,'path',[str(ROOT/'scripts/semantic_evaluation'),*sys.path]):
            import statement_package as client
            self.assertEqual(client.arguments(['verify','--package','file']).command,'verify')
            for argv in [['verify','file'],['verify','--package','a','--package','b'],['pack']]:
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    client.arguments(argv)
