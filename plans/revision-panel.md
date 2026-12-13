# Phase 3A · Frozen multi-regime qualification

13 December 2026. Follow [§2.4](../REVISEWAM_ARCHITECTURE_MASTER.md#s2-4) and the [2E replication](../reports/revision-replication-20261213/README.md). The goal is to identify where a forecast revision might help and what it must preserve. No adaptation, training, model selection or confirmation. Claims concern the original three-command menu in simulation.

## Roles and allocation

Before capture, reserve disjoint reset draws for qualification (6, seed 478801), possible future adaptation (6, seed 478802) and possible future evaluation (8, seed 478803). The latter two are allocations only. No captures, labels or decisions for them. Exclude the entire qualification cohort from both later roles, including every repeat, action and paired layout. Check distinct jitters and reject overlap with the previous panel studies and Pool A. Only the qualification schedule is executable here. No opening of reserved confirmation.

Draw independent uniform jitter ±2 mm, ±3 mm and ±4°. Each draw uses all six preparations below. Shuffle with seed 478901, rotate the order over draws and rotate a shuffled command order within each condition. One shared initial RGB pair per condition. Independent resets for all −12, +12, +32 mm commands in each of three rounds. The 36 conditions give 108 menus and 324 attempts. Keep every outcome. Never retry a started motion. Incomplete evidence cannot pass. No historical trial contributes to the new counts.

Use right fixture B, 142 mm body, near lip and the historical IO (24/35 mm) and OI (35/24 mm) guides. IO free and OI free use the bare table without a stop. IO close uses the historical 0.8 mm stop without pads. IO 16 and OI 16 use the same two 2 mm level pads and 16 mm stop gap as 2E, varying only guide layout within each draw. IO 4 keeps those pads at 4 mm clearance as an unresolved diagnostic.

## Frozen information and scoring

Use the unmodified v3 model panel and skills. Seal all three seeds' transport-weighted rankings from initial RGB, measured joints, calibrated kinematics, visually localized station and public commands before any motion. Resolve ties in ascending command order. Verify reverse replay. No setup labels, simulated state, stored goal-based crop, future views, step 90 or terminal fields in choices. Use decision images for initial localization and live sensors thereafter. Static geometry is for setup and integrity. True tab state is confined to post-settlement scoring and its verification. Require all skill targets to reproduce. Use the original terminal checker after 45 settling ticks. Partial seats count as failures.

Before opening grades, seal a separate diagnostic changing only predicted arrival grips to the frozen reader's wrist and four-tick finger codes. Use the original fixture image, scorer, predicted transport weights and tie rule. Require all commands to arrive for substitution. This diagnostic is unavailable at choice time. Independently verify the scores, branches and terminal verdicts. No learned update or new controller.

## Decisions fixed before motion

The independent unit is a draw. A sole reliable winner seats 3/3 while both alternatives seat 0/3. Any original or diagnostic choice used in a gate must agree across all three seeds and, for substitutions, all three rounds.

- Free retention requires paired sole +12 on IO and −12 on OI, both selected correctly, in at least four of six draws.
- IO close retention requires +32 selected and seated 3/3 on at least two draws. Separately require two draws with sole +32 before treating it as a unique +32 control.
- IO 16 requires at least two fresh draws with the replicated +32 miss (0/3), +12 success (3/3) and correction to +12 by observed grip substitution. Report IO 4 separately without pooling.
- OI 16 has no assumed winner. Two draws with the same sole winner qualify a repeatable outcome. Require two paired draws with the same ordered, distinct sole winners on IO 16 and OI 16 for a guide reversal. A no-win condition cannot supply forecast attribution.
- The core panel requires free retention, close retention and the IO 16 forecast case together. Report all six regimes even when individual checks fail. A positive core result would qualify a test of adaptation and retention only. It would not prove robot-selected revision. Keep failures with no alternative separate from ranking errors.
- Compare each frozen seed and its diagnostic to all three fixed actions by regime, full panel and a five-regime subtotal excluding IO 4. Report gains and losses relative to v3. Beating fixed choices alone cannot establish improved adaptation when v3 already switches. No automatic promotion or permission to train follows from this study.
