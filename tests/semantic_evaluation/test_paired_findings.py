"""Synthetic engineering checks. No model or scientific observations."""
import json
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from schema_study.source_grounded import finding_protocol as fp, finding_analysis as fa
from schema_study.source_grounded import evidence_runtime as runtime
from schema_study.source_grounded import paired_semantics as stats
from schema_study.source_grounded.statement_analysis import audit_records
from schema_study.execution.bp1_smoke import timing_identity
from test_statement_protocol import Tokenizer, content, schema

ROOT=Path(__file__).resolve().parents[2]
with patch.object(sys,'path',[str(ROOT/'scripts/semantic_evaluation'),*sys.path]):
    import positive_panel as panel
    import statement_package as client
    from freeze import freeze


def frozen():
    s=schema()
    s['predicate_levels']=[]
    for level in ('P0','P1','P2','P3'):
        groups={'Any_Relation':list(fp.TEMPLATES)} if level=='P0' else {k:[k] for k in fp.TEMPLATES}
        s['predicate_levels'].append(dict(level_id=level,categories=[
            dict(label=k,fine_members=v,definition='synthetic',category_id=k) for k,v in groups.items()]))
    return s


def item(**kwargs):
    row=dict(id='s1',sentence_ids=[0],full_statement='[A] may not activate [B] in adults.',
             relation_statement='[A] may not activate [B].',distinction='Association')
    return dict(row,**kwargs)


def inv(*units,doc=None):
    return fp.inventory(doc or content(),json.dumps(dict(status='located',complete=True,
                        statements=units or [item()])),True,[None,None])


def gold(label='Association'):
    return dict(entity_a_type='marker',entity_b_type='marker',relations=[label] if label else [])


def control(i):
    return dict(candidate_id=str(i),document_id=str(i),role=panel.ROLES[i%8],distance=i+1,
                corpus='biored',split='train',source_key='q'+str(i),gold=gold(),certainty=[None,None],
                content=content(),group='difficult' if i<4 else 'shared')


def result(label='Association',reverse='covered',support='entailment',status='positive'):
    x=inv()
    cell='E2/P0' if label=='Any_Relation' else 'E2/P3'
    parts=fp.propositions(gold(label),frozen(),cell) if status=='positive' else {}
    row=dict(condition=cell,candidate='a',status=status,corpus='biored',parts=parts,
             matches={'r1':['p1'] if label=='Association' else []},inventory_id='inv')
    return fa.outcome(x,row,dict(p1=support,p2='entailment',p3='entailment',r1='entailment'),
                      dict(r1=reverse,s1='uncovered'))


class Panel(TestCase):
    def test_reference(self):
        self.assertTrue(panel.eligible(gold(),frozen()))
        self.assertFalse(panel.eligible(gold(None),frozen()))

    def test_historical_exclusions(self):
        old=[control(i) for i in range(56)]
        for i in [0,1,3]:
            old[i]['gold']=gold(None)
        kept,archive=panel.lineage(old)
        self.assertEqual([r['candidate_id'] for r in archive],['0','1','3'])
        self.assertEqual([r['candidate_id'] for r in kept],['2','4','5','6','7'])
        old[2]['gold']=gold(None)
        self.assertRaises(ValueError,panel.lineage,old)

    def test_selection(self):
        pool=[control(i) for i in range(9)]
        pool[1]['distance']=0
        pool[2]['split']='test'
        pool[3]['gold']=gold(None)
        pool[4]['document_id']='5'
        a=panel.choose(pool,[control(0)],['0'])
        self.assertEqual(a,panel.choose(pool[::-1],[control(0)],['0']))
        self.assertEqual(len({r['document_id'] for r in a}),3)
        self.assertTrue(all(int(r['candidate_id'])>=4 for r in a))

    def test_gap(self):
        c=content()
        self.assertEqual(panel.separation(c),0)
        span=c['entities'][1]['mentions'][0]
        s=c['sentences'][1]
        span.update(text=s['quotation'],start=s['start'],end=s['end'])
        self.assertEqual(panel.separation(c),1)
        c['entities'][1]['identity']='a'
        self.assertRaises(ValueError,panel.separation,c)


class Inventories(TestCase):
    def test_repeated(self):
        x=inv(item(),item(id='s2'))
        self.assertEqual((x['R'],x['N']),(1,1))
        self.assertEqual(x['relation']['r1']['links'],['s1','s2'])

    def test_separate(self):
        x=inv(item(),item(id='s2',full_statement='[A] may not activate [B] in children.'))
        self.assertEqual((x['R'],x['N']),(1,2))
        y=inv(item(),item(id='s2',relation_statement='[A] may not activate [B] at a higher dose.',
                          full_statement='[A] may not activate [B] at a higher dose.'))
        self.assertEqual(y['R'],2)

    def test_one_unavailable(self):
        self.assertEqual(inv(item(relation_statement=None,distinction=None))['N'],1)
        self.assertIsNone(inv(item(),item(id='s2',relation_statement=None))['R'])
        self.assertIsNone(inv(item(full_statement=None))['N'])
        self.assertEqual(inv(item(full_statement=None))['R'],1)

    def test_source_syntax(self):
        for ids in ([],[-1],[0,0],[True],[9]):
            self.assertIsNone(inv(item(sentence_ids=ids))['N'])
        self.assertIsNone(inv(item(id='wrong'))['R'])
        for s in ('{}','[]','{"complete":true,"complete":false}'):
            self.assertFalse(fp.inventory(content(),s,True,[None,None])['syntax'])

    def test_anchored_context(self):
        child=item(id='s2',anchor='s1',full_statement='Activation may not occur in children.')
        self.assertEqual(inv(item(),child)['N'],2)
        self.assertIsNone(inv(item(),dict(child,anchor='s3'))['N'])

    def test_polarity(self):
        self.assertIsNone(inv(item(distinction='Negative_Correlation'))['R'])
        self.assertIsNone(inv(item(relation_statement='[B] may not activate [A].'))['R'])
        self.assertIsNone(inv(item(relation_statement='[A] may activate [B].'))['R'])

    def test_risks(self):
        for text in ('[A] does not activate [B].','[A] may not cause [B].',
                     '[A] may not activate [B] or Nemi.','[A] may not activate [X].'):
            self.assertIsNone(inv(item(relation_statement=text))['R'])
        self.assertIn('association_to_cause',fp.screen('[A] causes [B]','[A] associated with [B]',[])[1])
        self.assertIn('condition',fp.screen('[A] activates [B]','[A] activates [B] only if present',[])[1])

    def test_projection(self):
        for p in ('P1','P2','P3'):
            self.assertTrue(fp.compatible(frozen(),p,'Negative_Correlation','Negative_Correlation'))
        self.assertTrue(fp.compatible(frozen(),'P3','Bind','Bind'))
        self.assertFalse(fp.compatible(frozen(),'P0','Any_Relation','Bind'))
        self.assertFalse(fp.compatible(frozen(),'P3','Positive_Correlation','Negative_Correlation'))
        self.assertEqual(len(fp.propositions(gold(),frozen(),'E0/P3')),1)

    def test_independent_hypotheses(self):
        parts=fp.propositions(gold('Any_Relation'),frozen(),'E2/P0')
        a=fp.questions(inv(),parts)
        b=fp.questions(inv(item(full_statement='[A] may not activate [B] in children.')),parts)
        self.assertEqual(a['completeness']['premise'],b['completeness']['premise'])
        self.assertNotEqual(a['completeness']['items'],b['completeness']['items'])
        self.assertNotIn('activate',str(a['completeness']['premise']))
        self.assertNotIn('adults',a['support']['premise'])
        self.assertNotIn('positive',parts['p1']['text'])
        self.assertNotIn('Luro',str(a))

    def test_compact(self):
        body=dict(premise={},items={f's{i}':'x' for i in range(15)})
        q=fp.bind('completeness',body,'m',Tokenizer(),evidence='a'*64)
        self.assertTrue(q['protocol']['compact'])
        self.assertTrue(fp.parse(q,json.dumps(dict.fromkeys(body['items'],'Y')),True)[1])
        for s in ('{}','{"z":"Y"}','{"s1":"N","s1":"Y"}'):
            self.assertFalse(fp.parse(q,s,True)[1])
        body['items']=dict.fromkeys([f'r{i}' for i in range(80)],'x')
        self.assertRaises(ValueError,fp.bind,'completeness',body,'m',Tokenizer(),evidence='a'*64)

    def test_protocol(self):
        q=fp.bind('source',fp.prior.source_body(content()),'m',Tokenizer())
        r=runtime.row_for(q,'controls_source',Tokenizer(),'m',32768,True)
        self.assertEqual(timing_identity(r)['method'],'source')
        self.assertRaises(ValueError,runtime.row_for,q,'controls_source',Tokenizer(),'m',32768)
        self.assertRaises(ValueError,runtime.row_for,q,'controls_source',Tokenizer(),'m',6,True)
        self.assertEqual(runtime.EvidenceBinding.task_version,'semantic-task-v2')
        self.assertEqual(runtime.FindingBinding.task_version,'semantic-task-v2')
        self.assertEqual(runtime.protocol('pilot_judge')['limits'][0],192)
        self.assertEqual(runtime.protocol('pilot_judge',True)['limits'][0],122)


class Outcomes(TestCase):
    def test_supported_broad(self):
        r=result('Any_Relation')
        self.assertIn('supported_generalisation',r['tags'])
        self.assertEqual(r['levels']['relation']['K'],0)
        self.assertEqual(r['support']['relation']['fraction'],1)

    def test_floor(self):
        r=result()
        self.assertEqual([v['completeness'] for v in r['levels'].values()],[1,0])
        self.assertEqual(fa.patterns([r])['relation_positive_full_zero'],1)
        self.assertEqual(result(support='neutral')['levels']['relation']['K'],0)

    def test_missing(self):
        for level in fa.LEVELS:
            for status,bounds in [('miss',[0,0]),('invalid',[0,1]),('missing',[0,1])]:
                x=result(status=status)['levels'][level]
                self.assertEqual(stats.summarise([x])['known_bounds'],bounds)
                self.assertIsNone(x['support'])
        x=result(reverse='unknown')['levels']['relation']
        self.assertEqual(stats.summarise([x])['known_bounds'],[0,1])
        self.assertRaises(ValueError,stats.paired,[x],[dict(x,inventory_id='other')])

    def test_release(self):
        d=dict(unavailable=0,agreement=29,matrix={'neutral':{'neutral':8}},causal_errors=1)
        checks=dict.fromkeys(['identity','no_truncation','no_leakage','no_duplicate','tests',
            'protocol','priority','authority','receipt_integrity','no_context_promotion',
            'no_systematic_identity_or_qualifier_loss'],True)
        costs={k:dict(conservative=200) for k in ('source','judge')}
        rows=[dict(case=i,group='difficult' if i<4 else 'shared',terminal=True,usable=True,
                   flags=[],both_zero=False,full_zero=True,R=1,N=2,controls=[dict(parseable=True)]*2)
              for i in range(8)]
        self.assertTrue(fa.release(d,rows,checks,costs)['passed'])
        for r in rows:
            r['both_zero']=True
        self.assertFalse(fa.release(d,rows,checks,costs)['passed'])
        self.assertFalse(fa.release(dict(d,agreement=28),rows,checks,costs)['checks']['agreement'])

    def test_replay_and_bounds(self):
        self.assertRaises(ValueError,audit_records,[],dict(complete=False))
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'x'
            self.assertEqual(freeze(f,[1]),freeze(f,[1]))
            self.assertRaises(ValueError,freeze,f,[2])
        self.assertEqual(sum(x[0]*x[1] for x in fp.STAGES.values()),155648)

    def test_controls_roundtrip(self):
        cases=[control(i) for i in range(8)]
        source={c['source_key']:dict(raw=inv()['raw'],finish_reason='eos',completion_tokens=20,
                request_elapsed_seconds=1) for c in cases}
        frozen_inv=fa.inventories(cases,source)
        qs,links=fa.derive(cases,frozen(),frozen_inv,'m',Tokenizer(),'controls_judge')
        self.assertEqual(len(qs),32)
        answers={}
        for q in qs:
            kind=q['protocol']['kind']
            raw={k:('entailment' if kind=='support' else 'covered' if k[0]=='r' else 'uncovered')
                 for k in q['body']['items']}
            answers[q['cache_key']]=dict(raw=json.dumps(raw),finish_reason='eos')
        rows=fa.analyse(frozen_inv,links,qs,answers)
        self.assertTrue(all(x['usable'] for x in fa.controls(cases,frozen_inv,rows)))
        self.assertRaises(ValueError,fa.analyse,frozen_inv,links,qs,{})

    def test_pilot(self):
        cases=[]
        for i in range(48):
            c=control(i)
            def pred(positive,level):
                return dict(status='valid_positive' if positive else 'valid_negative',
                            prediction=gold(level if positive else None))
            cases.append(dict(c,group='pilot',corpus='biored' if i<24 else 'bc8',
                stratum=['both','P0_only','P3_only','neither'][i%4],
                history={'C.P0':pred(i%4 in (0,1),'Any_Relation'),'C.P3':pred(i%4 in (0,2),'Association')},
                secondary=pred(i<13,'Association')))
        source={c['source_key']:dict(raw=inv()['raw'],finish_reason='eos',completion_tokens=20,
                request_elapsed_seconds=1) for c in cases}
        frozen_inv=fa.inventories(cases,source)
        qs,links=fa.derive(cases,frozen(),frozen_inv,'m',Tokenizer(),'pilot_judge')
        self.assertLessEqual(len(qs),122)
        answers={q['cache_key']:dict(raw='{}',finish_reason='eos') for q in qs}
        rows=fa.analyse(frozen_inv,links,qs,answers)
        self.assertEqual(fa.report(cases,rows)['full']['bc8']['primary']['both']['n'],6)
        blind,key=fa.blind_review(cases,frozen_inv,rows)
        self.assertEqual(len(blind),12)
        self.assertNotIn('results',blind[0])
        cases[0]['stratum']='wrong'
        self.assertRaises(ValueError,fa.report,cases,rows)

    def test_owner_replay(self):
        from schema_study.source_grounded.diagnostics import contrast_manifest
        with patch.object(sys,'path',[str(ROOT/'scripts/semantic_evaluation'),*sys.path]):
            import finding_handoff as adapter
        with tempfile.TemporaryDirectory() as d:
            def seal(name,obj):
                return freeze(Path(d)/name,obj)
            package=dict(protocol=fp.VERSION)
            cases=[control(i) for i in range(8)]
            rows=contrast_manifest(json.loads((ROOT/'configs/semantic_evaluation/contrasts.json').read_text()),{})['rows']
            diag=[fp.bind('diagnostic',b,fp.stable_hash({}),Tokenizer(),variant=v)
                  for b,v in fp.prior.diagnostics(rows)]
            parts=dict(diagnostic_key=seal('key',dict(rows=rows)),cases=seal('cases',cases),
                       schema=seal('schema',frozen()),model=seal('model',{}),tokenizer=seal('tok',dict(identity='mock')),
                       batches=dict(diagnostics=seal('diag',diag),controls_source=seal('source',[])))
            def reply(raw):
                return dict(raw=raw,finish_reason='eos',request_elapsed_seconds=0.5,completion_tokens=50)
            labels=[r['expectation'] or 'neutral' for r in rows]
            raw={'diagnostics':{q['cache_key']:reply(json.dumps(dict(p1=v))) for q,v in zip(diag,labels)},
                 'controls_source':{c['source_key']:reply(inv()['raw']) for c in cases}}
            inventories=fa.inventories(cases,raw['controls_source'])
            qs,links=fa.derive(cases,frozen(),inventories,fp.stable_hash({}),Tokenizer(),'controls_judge')
            raw['controls_judge']={q['cache_key']:reply(json.dumps({k:('entailment'
                if q['protocol']['kind']=='support' else 'uncovered' if k.startswith('s') else 'covered')
                for k in q['body']['items']})) for q in qs}
            positions=fa.analyse(inventories,links,qs,raw['controls_judge'])
            stages={k:dict(stage=k,package=fp.stable_hash(package),raw=seal(k+'-raw',v),
                           receipt=dict(actual=20)) for k,v in raw.items()}
            stages['diagnostics']['assessment']=stats.diagnostic_summary(rows,labels)
            stages['controls_source'].update(inventory=seal('inventory',inventories),links=seal('links',links),
                                              next_requests=seal('questions',qs))
            stages['controls_judge'].update(positions=seal('positions',positions),
                                            assessment=fa.controls(cases,inventories,positions))
            evidence={k:seal(k,v) for k,v in stages.items()}
            evidence['measurements']={k:dict(requests=n,generated=n*50,generation_seconds=n/2,
                startup=16,validation=2,persistence=2,input_stress_ratio=1) for k,n in [('source',8),('judge',32)]}
            evidence['checks']=dict.fromkeys(('identity masking evidence no_systematic_failure '
                'both_completeness_levels no_truncation no_leakage no_duplicate tests protocol priority '
                'authority receipt_integrity no_context_promotion no_systematic_identity_or_qualifier_loss').split(),True)
            ref=seal('evidence',evidence)
            with patch.object(client,'verify',return_value=parts),patch.object(client,'response',
                side_effect=lambda p,s,*a:raw[s]),patch.object(client,'predecessor',
                return_value=evidence['controls_source']),patch.object(adapter,'load_tokenizer',
                return_value=(Tokenizer(),'mock')):
                result=adapter.assess(package,ref)
                self.assertTrue(result['passed'])
                self.assertEqual(result['full_zero_pairs'],8)
                self.assertEqual(result,adapter.assess(package,ref))
                raw['diagnostics'].clear()
                self.assertRaises(ValueError,adapter.assess,package,ref)
