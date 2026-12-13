# What the Phase 3B evidence supports

[3B report](../revision-adaptation-20261213/README.md) · [Read-only audit](retired-audit.json) · [Phase 3C experiment](README.md)

The expert is right to treat retrieval as a nonparametric version of the same architecture. Both methods predict a hand code from initial observations. Both use the current fixture image and the frozen downstream evaluator. The distinction lies in how they produce a forecast. Retrieval can test whether the learned correction does more than reuse existing experience.

**I would narrow four claims.** The eight draws involved fresh resets of two familiar guide layouts. They cannot establish optimality or transfer to an unseen rack family. The 97 seats from measured grips are a retrospective comparison. At least one action seated on 106 menus, so 96/97 is a misleading measure of how much opportunity the robot captured. A new reader or scorer was never removed in this comparison, so the study cannot establish that each individual component was indispensable. The support hardware is one plausible visual cue among others. Identifying it causally would need a controlled intervention.

## 1. Was a distance cue visible?

Yes on these retired starts. We inspected an existing pre-pickup distance in the [issued donor audit](../revision-adaptation-20261213/donors.csv). The three neighbors in all three supported conditions were exclusively practice examples. Their nearest distance is therefore also the distance to the practiced set. The key uses the existing two-view pooled DINOv2 representation. Each start contributes once. Repeating the same key across three commands or seeds would artificially increase the sample size.

| Condition | Starts | Minimum to maximum squared distance |
|---|---:|---:|
| IO 16 mm | 8 | 0.01238–0.02129 |
| OI 16 mm | 8 | 0.01158–0.02106 |
| IO 4 mm | 8 | 0.03294–0.04346 |

All eight paired 4 mm observations were farther away than their 16 mm counterparts in each layout. Nearest-neighbor membership and absolute distance answer different questions. Both conditions can select the same practice bank while one is much further from it. This result does not identify a causal image patch or prove separate linear decodability from a single view. We did not fit classifiers, optimize a cutoff or score a new policy on the retired panel.

## 2. Where were seats lost?

For both matched retrieval and the learned primary, the two free conditions retained all 48 wins and the close condition retained all nine wins in every seed. Retention of nine wins on 24 close menus is different from perfect performance. The only losses against v3 were at IO 4 mm. There, matched retrieval and the learned primary in seeds 1 and 2 each gained six and lost seven.

Seed 0 of the primary scored 92 versus 96 for matched retrieval. It lost **five** relative to retrieval on IO 16 mm, recovered **one** at IO 4 mm, and tied elsewhere. On IO 16 mm it switched on draws 7 and 8. Only draw 8 benefited. The observed difference does not diagnose overfitting.

## 3. What did reuse actually retrieve?

The pre-evaluation bank assigned each practice key the historical forecast whose measured code was closest to the practice mean. The source had to match the command and public station. The robot then queried that bank by the starting images alone. In the audit only, we joined the frozen assignments to historical setup records.

| Public offset | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| −12 mm | 6 far | 6 free | 6 free |
| +12 mm | 6 free | 5 free, 1 far | 6 free |
| +32 mm | 6 far | 5 free, 1 far | 6 far |

Across 54 seed-specific assignments, 34 came from free starts and 20 from the far stop at 40 mm. None crossed commands or came from close starts. These are assignments to old records, which may repeat. Reuse and matched retrieval issued identical actions on every 3B start in all three seeds. A nearest historical code always exists in a populated bank. Proximity by itself is insufficient to establish that every new hold belongs inside the historical distribution.

## Consequence for RQ3

The meaningful question is whether the robot can use past evidence to decide when its existing prediction should stand. We should count how often an expert is uniquely useful and how often the robot selects it. Designing until each method wins somewhere would make the comparison circular. The [prospective rule](../../plans/revision-selective.md) was fixed before this audit. The only new operating radius and reliability scores come from the separately collected calibration starts. No retired start is a calibration example, donor or test case.

## A denominator to keep explicit in the paper

The earlier [B and C panels](../../REVISEWAM_ARCHITECTURE_MASTER.md#s4-2) gave v3 24/32 and 14/18 respectively in each seed. It selected a winner on all 38 starts where the three-command menu offered one. Across all starts the result is **38/50 = 76%**. Twelve starts had [no winning command](../../REVISEWAM_ARCHITECTURE_MASTER.md#s4-6). Reporting 100% zero-shot seating without this qualification would misstate the evidence.
