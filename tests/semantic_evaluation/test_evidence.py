from unittest import TestCase
from schema_study.source_grounded.evidence import review_scope, sentence_evidence, validate_frame


class Evidence(TestCase):
    def test_panel(self):
        rows, requests, items = [], [], []
        frame = dict(protocol='balanced-detection-diversity/1',pilot_use='methods_only',
                     population_estimation=False, rows=rows)
        for i in range(48):
            corpus, split = ('biored','test') if i%2 else ('bc8','bc8')
            rows.append(dict(candidate_id=i, document_id=i, dataset=corpus, source_key=i+100,
                             sampling=dict(candidate_id=i,corpus=corpus)))
            requests.append(dict(candidate_id=i,document_id=i,request_id=i,cache_key=i+100,split=split,
                                 original_request=dict(cache_key=i)))
            items.append(dict(item_id=i+100,condition=dict(dataset=corpus,split=split)))
        validate_frame(frame, requests, items)
        for changed in (requests[::-1],requests[:-1],requests[1:]+requests[1:2]):
            with self.assertRaises(ValueError):
                validate_frame(frame, changed, items)
        with self.assertRaises(ValueError):
            validate_frame(frame, requests, [dict(items[0],item_id=0)] + items[1:])
        items[0]['condition']['dataset']='biored'
        with self.assertRaises(ValueError):
            validate_frame(frame, requests, items)

    def test_minimum_gap(self):
        spans=[dict(char_start=i,char_end=i+1,text='X') for i in (0,2,4)]
        row=dict(source_text='X X X',mentions_a=[dict(start=0,end=1)],mentions_b=[])
        self.assertIsNone(sentence_evidence(row,spans)['distance'])
        for i in (4,2,0):
            row['mentions_b'].append(dict(start=i,end=i+1))
            self.assertEqual(sentence_evidence(row,spans)['distance'],i//2)

    def test_context(self):
        source=dict(source='A. It may vary.', entities=[dict(role='a',mentions=[
            dict(start=0,end=1,text='A')])],sentences=[
                dict(sentence_id=0,start=0,end=2,quotation='A.'),
                dict(sentence_id=1,start=3,end=15,quotation='It may vary.')])
        atom=dict(original=dict(text='It may vary.'),issues=[],in_scope=True,strict_isolated=False,
                  quote=dict(start=3,end=15,sentence_id=1,whole_sentence=True))
        link=dict(role='a',start=0,end=1,reference_start=3,reference_end=5,reference='It')
        f=dict(sentence_ids=[0,1],atoms=[atom])
        v=review_scope(source,f,antecedents=[link])
        self.assertTrue(v['cross_sentence'] and v['atoms'][0]['in_scope'])
        self.assertIsNone(v['support'])
        self.assertIsNone(v['atoms'][0]['atomicity'])
        with self.assertRaises(ValueError):
            review_scope(source,f,antecedents=[dict(link,role='b')])
        atom['quote']['sentence_id']=0
        self.assertFalse(review_scope(source,f)['atoms'][0]['in_scope'])
        source['sentences'][1]['quotation']='changed'
        with self.assertRaises(ValueError):
            review_scope(source,f)
