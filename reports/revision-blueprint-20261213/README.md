# ReviseWAM development decision · Keep v3

13 December 2026 · [v1.0 blueprint](../../outputs/revision-study-baseline-20261212/REVISEWAM_ARCHITECTURE_MASTER.md#s18) · [Current master](../../REVISEWAM_ARCHITECTURE_MASTER.md#s21-25) · [Repeat protocol](../../plans/revision-blueprint.md) · [Fit protocol](../../plans/revision-blueprint-fit.md)

The frozen DINOv2 backbone helped predict four candidate hand measurements from the pickup archive. **None of the six candidates improved placement scoring enough to justify a new target.** The unchanged incumbent and every experimental DINOv2 ranking chose +32 throughout. The selector retained v3. No model was promoted.

![The eleven settings and their repeated winners alongside the six hand measurements](results.png)

## What happened when we repeated the starts?

We took the eleven nominal conditions with one successful action from §21.23. Each received two new sessions, fresh RGB capture and a shuffled complete menu of −12, +12 and +32 mm. The schedule deliberately reused the same commanded tab offsets and rotations, rack, guide, lip and stop. The unit of evidence is the condition. All 66 branches arrived, and the post-withdrawal grader recorded nine seats, 57 failures and zero partial seats.

| Original sole winner | Conditions | Same sole winner on both repeats | Same on one | Same on neither |
|---|---:|---:|---:|---:|
| +12 | 4 | 0 | 0 | 4 |
| +32 | 7 | 2 | 2 | 3 |

The screen required 3/4 and 5/7 respectively. The 22 repeats included two +12-only wins, seven +32-only wins and 13 starts with no successful command. Three repeats reversed the original winner. Two retained the same +32 winner across all three sessions, at original starts 13 and 14. Four other conditions had no winner on both repeats.

These starts were selected because each originally had a winner. The result estimates persistence on this selected set. It cannot estimate the prevalence of failure for arbitrary new starts. Only three repeats had the same command order as the original, and neither starting camera image was byte-identical to its original in any repeat. The study cannot separate changes in observation, controller response, execution order and contact dynamics. It does not establish multiple grip modes for identical sensor inputs.

A process interruption stopped two simulator launches before scene setup. The first seven sessions had complete traces. We verified zero attempts for the two interrupted launches and resumed the unstarted portion of the same schedule. The [interruption receipt](interruption.json) identifies the retained logs. All 22 capture and 22 execution sessions have successful completion receipts. No attempted branch was replaced.

## How the original five innovations were handled

| Route | Implementation and evidence | Decision |
|---|---|---|
| I1 · Multiple forecasts | [Mixture head](../../training/revision_blueprint/branches.py) with a one-component control, log-sum-exp likelihood, entropy and probability averaging after nonlinear scoring. Unit checks include invariance to component order. | Not fitted. Variable seating outcomes alone do not qualify separate grip modes. |
| I2 · Fixture representation | Frozen DINOv2 tokens for each end and the full rectified nest. Compared fixed concatenation, grip-conditioned attention and attention with pair loss. | No fixture arm passed both placement checks. |
| I3 · Feasibility | Permutation-invariant predictor trained on 12 complete sliding menus with visual labels. On six separate sliding development menus, learned risk had Brier 0.2222 versus 0.5249 for one minus the highest weighted score. | Eight of twelve training menus and four of six development menus had no winner. Constant risk of 2/3 also gives 0.2222. The model outputs stayed near that value. No calibrated warning or abstention. |
| I4 · Error attribution | Replaced forecast codes with the measured arrival codes for all three commands in hindsight, retaining the same transport scores and v3 scorer. | Zero ranking changes and zero rescues in all seeds on the 22 repeats. Better prediction of this code alone has no demonstrated benefit here. |
| I5 · Decision-aware forecasting | Matched DINOv2 early-pooling runs. The uniform model reproduced every archived parameter in all three seeds. Added squared teacher-gradient weighting or signed destination logit contrast in separate runs. | Mean grip MSE on 36 development pickups was 0.002888 uniform, 0.003255 weighted and 0.003167 contrast. Neither modification improved the first choice. |

## Can the system discover a better hand measurement?

This is the selection procedure in §§15–16. A candidate must explain held-out seating errors beyond cheaper alternatives and be predictable before pickup. A prospective comparison is required to establish utility.

| Placement evidence | Session-weighted Brier on four held-out folds | Separate development Brier |
|---|---:|---:|
| Frozen v3 | 0.13493 | 0.02305 |
| Old-code correction | 0.03983 | 0.02664 |
| Wider old-code correction | 0.02134 | 0.02354 |
| I2 fixed regions | 0.03824 | 0.02776 |
| I2 conditional attention | 0.02966 | 0.02980 |
| I2 attention plus pair loss | 0.02911 | 0.02947 |
| Two finger coordinates | 0.03433 | 0.02341 |
| Two wrist coordinates | 0.04439 | 0.02839 |
| Two combined coordinates | 0.05223 | 0.02740 |

Lower is better. The folds cover 224 prior placements and 36 sliding arrivals reviewed from RGB. All observations from one session stay together. The separate 96 development placements come from the historical distribution. The absolute difference between columns reflects different data mixtures. Frozen v3 had already seen the 224 historical training examples. These tests concern the incremental changes only.

| Candidate | Mean relative reduction in archive prediction error against strongest control | Transfer screen |
|---|---:|---|
| Wrist, one coordinate | −7.1% | Fail |
| Finger history, one coordinate | +7.4% | Pass |
| Combined, one coordinate | −2.1% | Fail |
| Wrist, two coordinates | +12.9% | Pass |
| Finger history, two coordinates | +9.2% | Pass |
| Combined, two coordinates | +11.7% | Pass |

Each refit was frozen before relabeling the 144 rack-free training pickups and 36 development pickups. Each measurement uses a single shared coordinate frame per seed. The archive comparison used within-command and station DINOv2 regression against mean, command, RGB and shuffled controls. We kept the rejected candidates in these diagnostics to show where they fell short. No forecast metric could reverse the failed placement screen.

## First choices and boundaries

The v3 and earlier DINOv2 scores were sealed before the repeat executions. The new model fits followed the stability check. The [new rankings](../../outputs/revision-blueprint-20261213-v1/shadow-rankings.json) are retrospective, with only starting RGB, measured joints, fixed calibration and the public command menu available at inference. Replaying v3 and the earlier forecasts reproduced every original score. The new rankings were sealed before their grade join. Every DINOv2 variant, including removal of the new hand term, matched v3 at **11/24** on the original starts and **7/22** on the repeats. The two groups overlap by design. Existing direct controls were replayed as historical comparators. No new matched direct-model superiority test or reserved evaluation was run.

Only visually reviewed outcomes supervised placement and menu-risk fits. Archived camera and finger readings supplied hand targets. The 103 supported destination pairs for I5 were frozen teacher comparisons, with no physical outcome assigned to a synthetic cross. Public preparation identifiers were used solely for pairing, eligibility and grouping. The new reader never sees a nest. The forecast never sees a future hand. The simulator provided scene setup, integrity checks and terminal grading. We omitted the three-second signal entirely. The incumbent, DINOv2 backbone, cameras, scorer, grip reader and motor routines remain unchanged.

**Next decision** · Localize the source of repeat variability before using IO winner labels to train another predictor. Start with a paired replay holding the exact controller RGB inputs and action order fixed, then compare against fresh rendering under the same reset. Keep the nominal condition grouped. If this removes the variation, investigate visual localization sensitivity. If the same sensor inputs still produce distinct measured grips, evaluate the I1 evidence requirements. Keep the original first-choice outcome throughout.

[Repeat log](repeats.csv) · [Incident table](incidents.csv) · [All replayed choices](choices.csv) · [Metrics](summary.json) · [Verification](verification.json) · [Code and replay](../../training/revision_blueprint/README.md) · [Checksums](SHA256SUMS)
