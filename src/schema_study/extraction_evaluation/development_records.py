"""Durable per-epoch prediction evidence, including unfinished assessments."""
import json,os
from pathlib import Path
from schema_study.models.joint_encoder import decode_heads
from schema_study.design.joint_contract import identity
from schema_study.extraction.joint_extraction import atomic_json
class DevelopmentRecords:
    def __init__(self,path,step,condition,threshold):
        self.path=Path(path);self.step=step;self.condition=condition;self.threshold=threshold;self.count=0
        self.counts={k:{label:{'tp':0,'fp':0,'fn':0,'support':0} for label in condition[k]} for k in ('entity_labels','predicate_labels')}
    def __enter__(self):
        self.path.mkdir(parents=True,exist_ok=True)
        import tempfile
        fd,name=tempfile.mkstemp(prefix='assessment-',suffix='.PRIVATE.jsonl',dir=self.path)
        self.file=Path(name);self.stream=os.fdopen(fd,'w');return self
    def record(self,row,encoded,outputs):
        a,b,r=outputs;p=decode_heads(a.tolist(),b.tolist(),r.sigmoid().tolist(),row['entity_labels'],row['predicate_labels'],self.threshold)
        self.stream.write(json.dumps({**{k:row[k] for k in ('example_id','candidate_id','document_id','dataset','split','condition_id','source_sha256') if k in row},'step':self.step,'prediction':p,'status':'valid_positive' if p['relations'] else 'valid_negative','target':row['target'],'encoded_input_sha256':identity(encoded),'logits':[x.tolist() for x in outputs]},sort_keys=True)+'\n');self.stream.flush();os.fsync(self.stream.fileno());self.count+=1
        for key,pairs in [('entity_labels',[(p['entity_a_type'],row['target']['entity_a_type']),(p['entity_b_type'],row['target']['entity_b_type'])]),('predicate_labels',[(p['relations'],row['target']['relations'])])]:
            for pred,gold in pairs:
                pred={pred} if isinstance(pred,str) else set(pred);gold={gold} if isinstance(gold,str) else set(gold)
                for label,c in self.counts[key].items():
                    c['tp']+=int(label in pred and label in gold);c['fp']+=int(label in pred and label not in gold);c['fn']+=int(label not in pred and label in gold);c['support']+=int(label in gold)
    def complete(self,expected):
        if self.count!=expected:raise ValueError('Development population incomplete')
        atomic_json(self.file.with_suffix('.summary.json'),{'complete':True,'count':self.count,'step':self.step,'per_category':self.counts,'records':str(self.file)})
    def __exit__(self,*args):self.stream.close()
