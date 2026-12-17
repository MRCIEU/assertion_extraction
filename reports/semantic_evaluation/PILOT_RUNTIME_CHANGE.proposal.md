# Mixed-corpus source binding

The historical proposal below predates the integrated validation path. Version 1 now binds the pilot frame in the task, approval and workload, verifies each corpus and split, and preserves the order of all frozen rows. The original indexed request identifier and the deterministic source cache key serve different purposes. The workload uses the latter. These checks confer no execution permission.

## Historical proposal


The verified four-case workload is BioRED only. The common SemanticBinding.prepare_task in src/schema_study/semantics/semantic_runtime.py currently requires BioRED for every deterministic source request, including a BC8 split. The frozen pilot has 24 BC8 cases. No mixed-corpus launch can use the unchanged check. Do not mislabel BC8 as BioRED.

Before any pilot release, require an independently reviewed, versioned task binding to the frozen sample, a digest-checked candidate-to-corpus and split map, and the exact condition in each workload item. Preserve the extraction-free schema, prompt hashes, model, tokenizer, population, request order and token limits. Scope the following change to a newly approved pilot only. Keep the prior check for all pre-existing tasks.

```diff
-        require(i['condition']['dataset']==('biored' if method in ('localisation','indexed_source','explicit_source','deterministic_source','clausal_source') else 'synthetic'),'Semantic smoke dataset changed')
+        if self.task.get('pilot_frame_ref') is not None:
+            require(method == 'deterministic_source', 'Unexpected pilot method')
+            frame = read_bound(self.task['pilot_frame_ref'])
+            by_id = {x['candidate_id']: x for x in frame['rows']}
+            require(len(by_id) == len(frame['rows']) == 48, 'Invalid pilot frame')
+            row = by_id[q['candidate_id']]
+            require(row['source_key'] == q['cache_key'], 'Incorrect source identity')
+            expected = {'bioRedTest': ('biored', 'test'), 'bc8Test': ('bc8', 'bc8')}
+            require((row['dataset'], q['split']) in expected.values()
+                    and row['dataset'] == i['condition']['dataset'], 'Foreign pilot corpus')
+        else:
+            require(i['condition']['dataset']==('biored' if method in ('localisation','indexed_source','explicit_source','deterministic_source','clausal_source') else 'synthetic'),'Semantic smoke dataset changed')
```

Require the approved frame digest in the dedicated approval and workload. Reject missing, swapped and duplicated IDs, a changed corpus or split, a non-pilot method and repeated receipts. Verify the two corpora and legacy paths under the canonical controller. This proposal does not change the shared implementation or grant permission.
