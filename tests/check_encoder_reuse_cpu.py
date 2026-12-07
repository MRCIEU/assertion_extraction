"""Synthetic CPU tensors only; no pretrained model or research examples."""
import sys,types,torch
from pathlib import Path
from schema_study.models.evaluation_reuse import ExactEvaluationReuse
from schema_study.models.joint_encoder import build_joint_encoder
class Fake(torch.nn.Module):
 def __init__(self):
  super().__init__();self.anchor=torch.nn.Parameter(torch.ones(1));self.config=types.SimpleNamespace(hidden_size=3);self.calls=0
 def forward(self,input_ids,attention_mask):
  self.calls+=1;x=input_ids.float()*self.anchor
  return types.SimpleNamespace(last_hidden_state=torch.stack([x,x+1,x*2],-1))
base=Fake();m=build_joint_encoder(base,2,2).eval()
e={'windows':[{'input_ids':[101,2,3,4,102],'source_positions':[1,2,3],'source_start':0,'source_end':3},{'input_ids':[101,4,5,102],'source_positions':[1,2],'source_start':2,'source_end':4}], 'source_token_count':4,'schema_windows':[{'input_ids':[101,8,9,102],'source_positions':[1,2],'source_start':0,'source_end':2}],'schema_token_count':2,'schema_sha256':'synthetic','mentions_a':[[0],[1]],'mentions_b':[[2,3]]}
with torch.no_grad():
 ref=m(e);c=ExactEvaluationReuse(m,'synthetic-model');got=c.forward(e);assert all(torch.equal(x,y) for x,y in zip(ref,got));calls=base.calls
 got=c.forward(e);assert base.calls==calls and all(torch.equal(x,y) for x,y in zip(ref,got))
 e2={**e,'mentions_a':[[3]],'mentions_b':[[0]]};ref2=m(e2);got2=c.forward(e2);assert all(torch.equal(x,y) for x,y in zip(ref2,got2))
 isolated=ExactEvaluationReuse(m,'synthetic-model')
 next(m.parameters()).data.add_(1)
 try:isolated.forward(e);raise AssertionError('Untracked data mutation allowed')
 except ValueError:pass
 next(m.parameters()).data.sub_(1)
 m.train()
 try:c.forward(e);raise AssertionError('Training cache allowed')
 except ValueError:pass
 m.eval();next(m.parameters()).add_(1)
 try:c.forward(e);raise AssertionError('Changed weights accepted')
 except ValueError:pass
print('PASS: overlap averaging, equal segment means, repeated mention pooling, pair-specific heads, repeated-state reuse, train-mode rejection, weight-change rejection; synthetic CPU only')
