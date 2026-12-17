## Scientific findings

### Detection and discrimination

The coarsest predicate model detected more annotated relationships in both evaluations. This came with more positive calls on reference negatives. On the common binary scale the accepted paired F1 advantage of P0 over P3 was 6.13 percentage points on BioRED test (95% interval 2.56 to 9.92) and 9.79 on BC8 (8.04 to 11.64). The development contrast was 5.83 points (0.78 to 11.32). Differences use unrounded rates. An unannotated pair can still have textual support.

The distinction between a detection, a label hit and an exact set reconciles the apparent discrepancy. All positive references contained one predicate. On BioRED test, 561 P3 detections comprised 411 exact sets, 12 with the right label and extra labels, and 138 with no correct label. Collapsing to P0 resolved 150 set errors. The per-class counts sum to 423. BC8 gave 2,180 exact, 83 partial and 627 disjoint detections, hence 710 resolved and 2,263 hits. Development gave 509, 12 and 163 respectively. No accepted score required correction.

|Reference-positive stratum|BioRED test n|Recall difference, pp|BC8 n|Recall difference, pp|
|---|---:|---:|---:|---:|
|Association|529|11.3|2,567|19.3|
|Positive correlation|279|19.0|1,680|21.3|
|Negative correlation|161|26.1|1,124|19.3|
|Chemical and gene|140|35.0|1,061|34.3|
|Disease and gene|275|7.6|1,506|9.4|
|Same sentence|808|17.2|4,437|23.2|
|Different sentences|189|12.7|1,236|9.7|

Association yielded the largest number of P0-only cases in each evaluation, partly reflecting prevalence. For chemical–gene pairs the paired differences were 35.0 points (13.5 to 51.6) and 34.3 (28.3 to 40.3). The corresponding disease–gene differences were 7.6 (0.3 to 16.7) and 9.4 (6.0 to 13.0). No interaction test was prespecified.

|Split and reference|Feature|All|Both positive|P0 only|P3 only|Neither|
|---|---|---:|---:|---:|---:|---:|
|Test +|Same sentence %|81.0|88.8|84.3|80.5|60.8|
|Test +|Median gap in tokens|8|6|8|9|17|
|Test +|Median document candidates|55|44|56|39|119|
|BC8 +|Same sentence %|78.2|82.2|86.3|71.8|63.5|
|BC8 +|Median gap in tokens|10|8|9|12|15|
|BC8 +|Median document candidates|71|64|78|77|72|
|Test −|Same sentence %|31.1|31.2|35.4|34.2|30.7|
|Test −|Median gap in tokens|52|31.5|31|40|55|
|BC8 −|Same sentence %|36.3|46.9|40.2|23.6|35.7|
|BC8 −|Median gap in tokens|41|21|23|38|46|

Both models tended to miss positive pairs with more distant mentions. The high density of the jointly missed BioRED cases did not recur on BC8. Median A mentions among positive pairs were seven for both and P0-only, four for P3-only and three for neither in both evaluations. The ordering rule favours earlier mentions. Among negatives called by both, P3 emitted Association alone in 117/250 and 651/1,157 cases. These descriptive comparisons cannot establish why a prediction was made.

### Which labels account for convergence?

|Shared positives, common P1|Positive correlation F1|Negative correlation F1|Other F1|
|---|---:|---:|---:|
|Test P1 / P2 / P3|73.87 / 72.19 / 73.05|78.26 / 76.25 / 77.42|77.14 / 75.83 / 78.90|
|BC8 P1 / P2 / P3|69.24 / 70.86 / 70.43|86.60 / 86.23 / 85.93|80.22 / 80.96 / 81.12|

The small common-P1 spread persisted across all three broad categories. On the shared common-P2 task, P2 and P3 scored 74.57 and 76.54 micro F1 on test and 78.53 and 78.46 on BC8. Neither predicted Bind. Test had no shared Bind positives, whereas BC8 had 22. Supported macro F1 on BC8 fell to 67.15 and 67.04. Only 457/997 and 2,246/5,673 positives entered these comparisons. Model-specific and complete estimates use different denominators. No equivalence margin was tested.

|P3 class|Test gold / called / correct|BC8 gold / called / correct|
|---|---:|---:|
|Association|529 / 424 / 207|2,567 / 2,492 / 1,136|
|Positive correlation|279 / 343 / 140|1,680 / 1,120 / 540|
|Negative correlation|161 / 166 / 68|1,124 / 1,034 / 510|
|Bind|5 / 0 / 0|107 / 0 / 0|
|Comparison|6 / 3 / 2|13 / 24 / 0|
|Cotreatment|14 / 6 / 6|169 / 115 / 77|
|Drug interaction|2 / 0 / 0|0 / 0 / 0|
|Conversion|1 / 0 / 0|13 / 0 / 0|

Singleton substitutions from Association to Positive correlation occurred 55 and 118 times. The reverse occurred 30 and 298 times. Of 107 BC8 Bind cases, 64 had empty outputs, 35 Association and eight Negative correlation. Comparison on BC8 illustrates a predicted category without a hit. Drug interaction has no BC8 recall denominator. A zero score should therefore be interpreted with the class counts.

### Representation and the scientific contrast

The 3,880 positive training assignments yielded 0, 1.422144, 1.636625 and 1.667775 bits. P1 and P2 retained 85.27% and 98.13%. P2 split the 2,159 assignments in the P1 remainder. P3 split just 73 residual assignments. Entity refinement affected 2,521, 1,955, 2,521, 462 and 288 distinct training concepts in successive transitions. At E4 it separated 3,674 chemical, 3,223 disease and 222 variant arguments. At E5 it separated 2,389 chemical and 1,920 disease arguments. The largest category still represented 44.40% at E3–E5. Training E5 contained 15,229 residual arguments. Two E5 categories absent from training appeared in 21 test positions, and eight appeared in 252 BC8 positions. A small entropy gain may conceal an important rare distinction. Label entropy cannot measure semantic completeness.

Every candidate retained the same source positions, overlap, mention coverage and relative document weight. A single source window containing both targets was absent for 15 training, seven development, three test and 150 BC8 candidates at every level. Full token coverage cannot establish that the relevant finding influenced a decision.

For a fixed checkpoint, the class logit contains the additive term W_context × mean(schema) / 2. The term is constant across candidates within a condition. It cancels from between-candidate differences for the same class before floating-point rounding. It can shift class boundaries. There is no explicit token-level matching of definitions against evidence. During training the shared encoder receives gradients from both segments. Longer schemas increase computational work and dilute each schema position within its half of the context. They can alter random-number consumption, while the number of competing classes changes the head size and objective. This design estimates the difference between deployed representations. A claim about granularity alone would require a separate controlled design.

### Hardware evidence and planning

Job 20618022 used a 24,124 MiB RTX 3090. Its 16 examples each used 35 windows, totalling 282,567 processed tokens. Update three from step two and its replay took 53.55 and 49.46 seconds with approximately 2.83 GiB allocated and 3.03 GiB reserved at peak. All seven state comparisons matched. This is one update and its replay. The model, tokenizer paths, scientific configuration, precision, windowing and accumulation correspond. The validation checkpoint and publication interval differ from formal training. The operational code now supports exact token reuse and timed operations. The old run did not validate the current selected-checkpoint cache or sustained performance.

E3 and E4 fall inside the prior capacity envelope. Require current condition bindings and the applicable hardware receipt. E5 reaches 15,859 logical training tokens and 16,036 across all splits, versus 15,607 observed historically. Verify the longest genuine training and evaluation cases, restart and memory on the current implementation. Check evaluation reuse separately.

The original estimates in execution/axis_costs.py (13–36) interpolate training from 55,913 seconds to one long update and its replay. The development allowance of 7,063 seconds assumes 8.505 candidates per second. The residual of 3,804 seconds covers loading, checkpoints and other overhead. Final evaluation adds 4,570 seconds. The baseline is the average E2/P0–P2 workload. The conservative calculation also considers token-proportional growth. It does not measure long-schema validation throughput, repeated cache invalidation, aggregation overhead or all continuation costs.

Existing exact operations receive no further time discount. A sensitivity scenario adds 15 minutes per additional planned training segment if the residual proves insufficient. At E5 a single BC8 pass would process 471,136,856 tokens without reuse. A fixed-checkpoint simulation in candidate-ID order with eight document slots requires 10,258,304, versus 169,448 if each document were encoded once. These are theoretical token counts with no allowance for verification, pooling or storage. No timed speed-up or GPU authority follows.
