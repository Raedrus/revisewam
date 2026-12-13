# The forecast error replicated. A fixed +12 mm choice still scored highest.

**ReviseWAM · Phase 2E · 13 December 2026 · Frozen Isaac Sim development replication**

The predeclared forecast test passed on **two of eight fresh draws** at 16 mm. Every seed picked +32, which stalled 0/3, while +12 seated 3/3 on each of those draws. Substituting the observed grip codes alone made every ranking switch to +12. There were **zero strict paired reversals**. Even the retrospective rankings scored 23/48 against 24/48 for a constant +12 choice.

The evidence supports diagnosing a forecast error. It leaves open whether ReviseWAM can use pre-pickup observations to improve on a simple fixed command. Keep the incumbent frozen. No RQ3 discovery or deployment improvement is established.

[Pre-motion rules](../../plans/revision-replication.md) · [Phase 2D](../revision-attribution-20261213/README.md) · [Source and replay](../../training/revision_replication/README.md) · [Decision](summary.json) · [Ledger](SHA256SUMS)

![Seats by draw and command at both clearances, compared with each fixed command](replication.png)

## What repeated

We used eight previously unseen randomized layouts. Each draw had two stop gaps, 4 and 16 mm. We retained the level pair of 2 mm pads, green stop, right IO rack, 24/35 mm guides, near lip, 142 mm body, original jitter ranges and shared localization. We deliberately excluded the single pad to focus on the requested level-support replication. Phase 2D contributed no trials to these counts. A menu is one round of three separately reset commands. The 48 menus span 16 conditions and only eight independent layout draws. All seeds share the same physical outcomes.

| Draw | Condition | Gap | +32 seats | +12 seats | Retrospective choice | What happened with +32 |
|---|---:|---:|---:|---:|---|---|
| 3 | 6 | 16 mm | 0/3 | 3/3 | +12 in all nine rankings | Three vertical stalls |
| 5 | 10 | 16 mm | 0/3 | 3/3 | +12 in all nine rankings | Three vertical stalls |
| 1 | 2 | 4 mm | 0/3 | 3/3 | +32 in all nine rankings | Three partial seats after release |

These were the only three repeatable solvable misses. All three seeds originally chose +32 on every condition. For each 16 mm case, the +12 minus +32 weighted score margin moved from between −0.820 and −0.761 to between +0.866 and +0.877 after substitution. In the 4 mm case the margin remained negative. The original scorer can exploit the measured hold in the two stall cases. The released partial-seat case remains unresolved.

[All conditions](conditions.csv) · [Paired draws](pairs.csv) · [Score margins](margins.csv) · [Individual rankings](score-replay.csv) · [Per-seed gates](seeds.csv)

## Fixed commands and the limit of adaptation

| Method or reference | 4 mm, 24 menus | 16 mm, 24 menus | All 48 |
|---|---:|---:|---:|
| Fixed −12 | 0 | 0 | 0 |
| Fixed +12 | 12 | 12 | **24** |
| Fixed +32 | 11 | 0 | 11 |
| Frozen pre-pickup v3, each seed | 11 | 0 | 11 |
| Observed-grip replay, each seed | 11 | 12 | 23 |
| At least one executed command seated | 18 | 12 | 30 |

The observed-grip replay selected +12 on every 16 mm menu and +32 on every 4 mm menu. No gap value entered the ranking. This pattern accounts for the entire gain of 12 seats over v3. The replay recovered six seats that fixed +12 missed and lost seven that +12 won, all at 4 mm. The one-seat difference is descriptive and cannot establish population superiority. A successful pre-pickup repair would need to distinguish useful cases within the same gap.

The six +32-only seats appeared in draws 2, 3 and 8 at 4 mm. The +32 versus +12 seat counts there were 3 versus 1, 2 versus 0 and 2 versus 0. None gave a 3/3 versus 0/3 advantage for +32. Only draw 2 preserved a 3/3 +32 choice at 4 mm, and +12 seated twice at 16 mm on that draw. No draw met the strict opposite-winner test. A broad switch based on clearance alone would miss the unresolved variation.

[Totals](totals.csv) · [Paired comparisons with fixed choices](fixed-comparison.csv) · [Every winner set](menus.csv)

## What failed physically

All 144 attempts lifted and arrived. The frozen checker counted 35 seats, 17 partial seats and 92 other failures after 45 settlement ticks. There were 72 withheld releases and 37 nonseating releases, including the partial seats. Every −12 attempt stalled. At 16 mm every +32 attempt stalled, while +12 released on all 24 and seated on 12. At 4 mm both positive commands released on all attempts.

No tested command seated on 18 of 48 menus. Exactly one succeeded on 25 and two on five. Three conditions had zero seats in nine attempts. Six conditions had a 3/3 winner. Ten of 48 condition–command groups mixed successes and failures. All remain in the denominators. This study measured outcomes in simulation and cannot establish contact mechanics or real-world reliability.

[Command breakdown](execution.csv) · [All 144 attempts](attempts.csv)

## Information boundary

- The [registered allocation](../../outputs/revision-replication-20261213-v1/manifest.json) and decision rules preceded capture. The eight Phase 2D modules for setup, collection, tracing, ranking and verification were reused byte for byte. The same v3 seeds, reader, forecaster, fixture encoder, scorer and motor routines were retained. DINOv2 remained outside the incumbent path. No optimizer ran.
- The [sealed choices](../../outputs/revision-replication-20261213-v1/decisions.json) used initial workspace and wrist RGB, measured joints, their kinematics, public commands and calibrated station localization from RGB. The scorer used a freshly derived nest crop. The runner's stored crop, setup pose, stop gap, draw identity, simulator state, future frames and step-90 signal were excluded. The calibration and nominal tab geometry remain engineered priors.
- Geometry served setup and integrity checks. Live feedback and wrist corrections drove motion after shared initial localization. Replay matched 38,030 GRASP, 16,431 CARRY and 31,895 PLACE targets. The physical tab state was used only to score the settled outcome and verify that score.
- [Retrospective rankings](../../outputs/revision-replication-20261213-v1/substitutions.json) used each branch's arrival wrist crop and four finger ticks through the existing reader. Only the predicted grip codes were replaced. Nest image, scorer, predicted transport weights and tie order were identical. These rankings were sealed before opening grades. Access to all three future observations makes this a diagnostic, unavailable at the original decision.
- [Separate model replay](boundary.json) reproduced all 144 original and 432 retrospective weighted scores exactly. [Independent checks](independent.json) reconstructed all 144 terminal checks and 144 seed-menu comparisons. [291 tests passed](tests.txt). This verifies the exercised paths. The confirmation split stayed sealed.

## RQ3 decision

Keep the 16 mm stall cases as a replicated example of forecast-related failure. The current evidence does not justify training a new hand coordinate or promoting a forecast repair. The remaining decision question is whether pre-pickup sensor evidence can reliably identify the 4 mm starts where +32 improves on +12 without sacrificing the +12 wins. Use fixed +12 as the baseline for that question. Require reliable opposing winners and a fresh sensor-only advantage before claiming the robot has learned when to revise its prediction. Hold further scale-up and confirmation.
