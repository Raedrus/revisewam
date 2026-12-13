# Sliding practice repaired grip scoring after pickup. First choices did not improve.

[Master §21.19](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-19) · [Plan](../../plans/revision-sliding.md) · [Inference audit](inference.md) · [Replay instructions](replay.md) · [Decision record](results.json)

**12 December 2026 · Isaac Sim development study.** Keep v3. Training a larger scoring head on actual sliding arrivals was enough to recover the two available wins from measured grip codes in every seed. When the same head received the predicted grip before pickup, one seed lost both wins. The extra wrist feature did not beat its generic control. No new representation, policy change or autonomous discovery qualifies.

## What the robot could choose in advance

The ranker scored the same three commands from the starting cameras and joint readings. We sealed the predictions, replayed them, then ran every command once from each reset. The six held-out starts included exactly two solvable starts, numbers 4 and 6. Only −12 mm worked on either one. All three commands stalled on the other four starts. They remain in every first-choice denominator.

| Model before pickup | Seats in six starts by seed 0 / 1 / 2 | Choice pattern |
|---|---|---|
| Fixed −12 baseline | 2 / 2 / 2 | Same command at every start |
| Original v3 | 2 / 2 / 2 | Always −12 |
| Small correction on existing code | 2 / 2 / 2 | Always −12 |
| Larger correction on existing code | 0 / 2 / 2 | Always +32 in seed 0, always −12 otherwise |

These results come from a forced comparison of all three physical branches. They cannot demonstrate adaptive selection because no other command won. Measured hands from alternative actions were unavailable at decision time. The extra hand feature has no pre-pickup forecast and receives no entry in this table.

[Issued choices](before-pickup.csv) · [Full score records](../../outputs/revision-sliding-20261212-v1/development/sensor-decisions.json) · [Every attempt](executions.csv)

## What did the practice fix?

We supplied each scorer with the actual arrival wrist image and last four finger samples for each option. The original grip reader returned the same four values for each model comparison within a seed. This is a hindsight diagnostic. The pre-pickup policy cannot look at three future wrists.

| Scoring method | Held-out training Brier | New arrival Brier | Correct weighted choices out of six, seeds 0 / 1 / 2 | Historical Brier |
|---|---:|---:|---|---:|
| Frozen v3 | 0.42908 | 0.40770 | 0 / 2 / 0 | 0.02305 |
| Larger head trained on straight practice | — | 0.42648 | 0 / 2 / 0 | 0.02487 |
| Small correction trained on sliding practice | 0.08182 | 0.04078 | 2 / 2 / 2 | 0.03565 |
| Larger correction trained on sliding practice | 0.08362 | 0.00697 | 2 / 2 / 2 | 0.02306 |
| Extra learned wrist and finger value | 0.20858 | 0.00059 | 2 / 2 / 2 | 0.02507 |
| Generic value without spatial weighting | 0.20838 | 0.00052 | 2 / 2 / 2 | 0.02510 |
| Constant value | 0.17286 | 0.06912 | 2 / 2 / 2 | 0.03393 |
| Extra value removed | 0.08182 | 0.04078 | 2 / 2 / 2 | 0.03565 |

Brier is the average squared difference between seat score and binary outcome, lower is better. The first column holds out four complete sliding resets at a time and uses reviewed RGB labels. New arrival Brier uses the separate 18 development physical grades. The historical column weights ten sessions of 96 reviewed placements equally. All values average three seeds that share the same executions. The straight-practice control reuses its previous checkpoint on the exact same new observations. Its practice pool differed in size, fixtures and command menu.

- **Existing code.** On the 12 grouped training holdouts, measured-hand hits rose from 0 / 4 / 0 to 3 / 4 / 4 with the larger correction. It improved ordering and Brier on both cohorts in seeds 0 and 2, retained the six right-guide wins per seed, and met the 0.005 historical tolerance. The smaller correction exceeded that tolerance.
- **Extra information.** The learned value had very low error on the six fresh starts. It did worse than the larger old-code head on the grouped holdouts, failed to beat the generic control consistently, and removing it cost no development wins. There is no evidence here that another grip dimension is needed.
- **What changed.** The original scorer assigned the six failed +12 options mean seat scores of 0.997, 0.987 and 0.996. With the larger correction those scores fell to 0.002, 0.011 and 0.002. The original reader already ranked both successful −12 arrivals above all four failed −12 arrivals within each seed on these six starts. This exploratory comparison does not establish a general success detector. Only four training seats and two development seats were observed.

[Seed metrics](metrics.csv) · [Measured hands](measured-hands.csv) · [Within-command check](within-command.csv) · [Right-guide retention](retention-guides.csv)

## Where first choice broke

On the final reset in seed 0, the larger correction gave −12 a seat score of **0.00217** from the forecast and **0.84290** from the measured grip. The failed +32 received 0.00416 from the forecast. The forecast therefore selected +32. The [controlled substitution](substitution.csv) kept the same fixture encoding, weights, commands and transport scores. Only the source of the grip code changed. This localizes a mismatch between the forecaster and the revised scoring head. It cannot identify a missing physical quantity.

| Command | Wrist before PLACE | Settled outcome |
|---|---|---|
| −12 | [Wrist](../../outputs/revision-sliding-20261212-v1/development/trials/1b4b3a4085bfb41932d0/arrival-wrist.png) | [Seated](../../outputs/revision-sliding-20261212-v1/development/scoring/1b4b3a4085bfb41932d0/settled-outcome.png) |
| +12 | [Wrist](../../outputs/revision-sliding-20261212-v1/development/trials/94ac4c2dc506503535cb/arrival-wrist.png) | [Stalled](../../outputs/revision-sliding-20261212-v1/development/scoring/94ac4c2dc506503535cb/settled-outcome.png) |
| +32 | [Wrist](../../outputs/revision-sliding-20261212-v1/development/trials/4177aa49fb5f23b36968/arrival-wrist.png) | [Stalled](../../outputs/revision-sliding-20261212-v1/development/scoring/4177aa49fb5f23b36968/settled-outcome.png) |

## Evidence and boundaries

- All 72 simulator attempts arrived. The 18 qualification attempts provided four solvable starts and two with no winner. Qualification controlled whether to collect more data. None entered fitting. The 36 training attempts included eight whole no-win starts. All 18 held-out attempts remained in evaluation.
- A single assistant reviewed [shuffled terminal images](../../outputs/revision-sliding-20261212-v1/visual/scoring/blind-review/panel-01.png) with commands, identities and simulator verdicts hidden. All four seats and 32 misses agreed with the later physical audit. There was no second human review. Only RGB labels supervised the new heads. Simulator state was used for scene setup, qualification and evaluation.
- Each comparison reused [the previous fitting procedure](../../plans/revision-placement-fit.md) with 224 historical TRAIN placements plus 36 sliding examples, equal pool weight and 160 updates per fitted stage. All 12 checkpoints reproduced exactly. No development endpoint was selected or promoted.
- All 24 starts reproduced the frozen scores from RGB and joints. All 10,476 PLACE targets reproduced exactly from sensor feedback. The [inference audit](inference.md) covers the known station map, calibrated cameras, fixed tab dimensions and limits of the motor logs. The 190-test suite passed. The reserved cohorts and PDF were untouched.

**Next test.** Keep the four-value reader and the larger offline head fixed. On the old pickup archive, check whether a start-only predictor can forecast the parts of the existing code that change the score. Compare against the frozen forecast and fixed-action baselines. Require a separate set of solvable starts with different winning actions before claiming better first choices.

[Implementation](../../training/revision_sliding/) · [Previous study](../revision-placement-20261212/README.md) · [Before-label hashes](before-labels.sha256) · [Checksums](SHA256SUMS)
