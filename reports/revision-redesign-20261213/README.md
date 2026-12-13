# Did feedback teach a better first grasp?

**13 December 2026 · ReviseWAM development pilot · Keep frozen v3**

The new reader learned from a batch of earlier attempts. The two-coordinate DINOv2 model improved over its own archive-only version in every seed. It tied the existing policy on fresh starts. No proposed reader passed the placement screen. The study stops before confirmation.

[Design](../../plans/revision-learning-redesign.md) · [Execution contract](../../plans/revision-redesign-run.md) · [Code and replay](../../training/revision_redesign/README.md) · [Audit](verification.json) · [Checksums](SHA256SUMS)

![Seating counts by seed with outcomes on all 24 development menus](feedback.png)

## What the robot learned

The decision was a single grasp offset of −12, +12 or +32 mm. For each start, the ranker saw the same pre-pickup workspace and wrist RGB, joints, fingertip derived from those joints, visible station and candidate command. The hand reader saw wrist RGB and four finger samples during training. The forecaster had to anticipate the reading from the start. GRASP, CARRY and PLACE stayed unchanged. The three-second signal was omitted. Simulator state was confined to setup, integrity checks and evaluation.

**A · Reuse old recordings.** We trained a hand reader on visual placement examples and propagated held-out pickup prediction errors through a ridge regression fit on old recordings. Each of four inner fits used six pickup sessions to predict two. No terminal label was assigned to an old pickup. The data comprised 260 training and 96 separate development placements, plus 144 training and 36 development pickups. The 36 sliding training placements contributed hand, destination and visual outcome only. Prior repeat studies stayed out of training.

**B · Learn from interaction.** After locking A, we executed 144 new attempts on 12 fresh conditions. Every condition had four randomized menus. A blind assistant review of shuffled terminal images recorded 13, 23 and 7 seats for the three commands respectively. All 12 conditions had a repeat with different outcomes across commands. The model learned both absolute task success and a smoothed preference from discordant paired outcomes. It could now change how it read old wrist images in response to errors made before pickup. This was one batch update. B uses fresh pickup-to-outcome supervision and cannot establish the fixed-archive claim.

Independent grading subsequently agreed with 144/144 training reviews and 70/70 readable development reviews. The two absent images remained unknown. A single assistant reviewed the images. There was no second visual annotator. No physical verdict entered a loss, calibration, retraining decision or candidate choice.

## Did the update improve selection?

All policies were scored before motion. Each alternative was executed on a separate reset. A menu is a matched set of attempts, so its results do not establish what would have happened in the identical physical trajectory. The six conditions are the units of evidence. Three model seeds share those executions.

| Selected comparisons | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Frozen v3 | 17 | 17 | 17 |
| A · DINOv2, two coordinates | 16 | 9 | 16 |
| B · DINOv2, two coordinates | 17 | 17 | 17 |
| B · Same, stop the gradient to archive targets | 17 | 8 | 17 |
| B · Same, remove the task loss | 12 | 14 | 14 |
| B · Same, remove the preference loss | 17 | 17 | 17 |
| B · Same, remove the predicted detail | 12 | 8 | 16 |
| B · Direct outcome model, with or without auxiliary grip | 9 | 9 | 9 |
| B · Hybrid, two coordinates | 17 | 17 | 17 |
| Always −12 / always +12 / always +32 | 8 / 9 / 3 | 8 / 9 / 3 | 8 / 9 / 3 |

Seats out of **22 complete menus**. The two-coordinate DINOv2 arm illustrates the mechanism. No model was selected on these results. [All policies](policies.csv) include the one-coordinate versions, modality removals, sequential and generic residuals, direct controls and upper/lower bounds for every unknown. [Paired comparisons](paired.csv) give six individual condition differences, equal-condition means and dispersion. [Commands and scores](choices.csv) include every pre-motion choice. [Raw score diagnostics](scores.csv) use the transport-weighted ranking score before calibration and report errors on all 70 graded branches.

- Against A, the B model gained **1, 8 and 1** seats and lost none on the complete menus. The especially poor second A seed chose −12 on 23 of 24 starts. The effect depends on initialization.
- Against v3, B switched **1, 1 and 0** choices in the three seeds across all 24 starts. It gained and lost zero seats. Both seated **19/24**, or 79.2% with equal condition weights. The two unobserved outcomes were alternatives neither selected. Restricting to the 21 menus with every motor trace gives **16/21** for both. Their paired difference is zero in every condition.
- Against the direct outcome model, B gained nine and lost one on the 22 complete menus. The equal-condition difference was +33.3 percentage points. The direct model chose +12 throughout. Removing task supervision hurt every seed. Removing just the preference term changed no choices from this B model. Detaching the gradient hurt one seed on complete menus. This gives limited evidence about the specific benefit of the gradient.
- Four complete menus had no seat, 16 had one and two had multiple seats. In both incomplete menus v3 seated. The **only** observed opportunity to improve on v3 was condition 1, run 3 in the figure. +12 seated and v3 chose +32. On run 4 the winning command reversed. The revised model missed the same opportunity. Even perfect hindsight on these menus would yield **20/24**, only 4.17 points more than v3. This is an accounting bound for these attempts, with no implication that the successful alternative was predictable.

## Did a better representation qualify?

Positive gains favor the new reader. Archive gain is relative normalized MSE reduction against the best mean, station/command, RGB or shuffled control per seed. Placement gains subtract reader Brier from the strongest control Brier per seed. These measure placement from the **observed** hand. Fresh task scores measure first choice from the **forecast**.

| Track and encoder | Width | Archive gain | Grouped Brier gain | Separate Brier gain |
|---|---:|---:|---:|---:|
| A hybrid | 1 | −8.60% | −0.0269 | −0.0020 |
| A hybrid | 2 | +7.48% | −0.0269 | −0.0025 |
| A DINOv2 | 1 | +8.87% | −0.0099 | −0.0187 |
| A DINOv2 | 2 | −3.45% | −0.0091 | −0.0202 |
| B hybrid | 1 | +4.25% | −0.0194 | −0.0001 |
| B hybrid | 2 | +4.80% | −0.0208 | −0.0016 |
| B DINOv2 | 1 | −1.90% | −0.0177 | −0.0139 |
| B DINOv2 | 2 | +11.69% | −0.0122 | −0.0125 |

Three of eight passed archive predictability (at least 5% mean gain and positive in two seeds). All had brightness drift below 0.012. None met the required +0.005 placement gain on both splits with two improving seeds. The new DINOv2 baseline gave mean separate Brier **0.2051** versus **0.0230** for the frozen hybrid baseline. The configurations differ in head and training history too. This comparison does not isolate the backbone. Preserve the original reader and scorer. The full DINOv2 learned path replaces CoordConv. The hybrid keeps v3 transport, grip codes and fixture scoring.

[Qualification](screens.csv) · [All placement and transfer results](fit.csv) · [Forecast errors by station and command](cells.csv) · [Updates and gradients](budget.csv)

## What varied between repeats?

The independent diagnostic used four older settings and two commands per setting, each repeated three times per arm. With live reset RGB, **5/8** command–condition groups changed seating outcome. Reusing the recorded reset views for localization reduced that to **1/8**. Average within-group range in lift correction fell from 1.601 to 0.231 mm. The corresponding jaw-gap range fell from 0.107 to 0.000065 mm. Total seats were 7/24 live and 8/24 cached. This implicates sensitivity to recaptured views. Caching changes the input to localization and does not prove that rendering alone causes the failures. It is a diagnostic intervention only.

[Diagnostic ranges](diagnostic.csv) · [48 attempts](diag-attempts.csv) · [144 training attempts](train-attempts.csv) · [72 development attempts](dev-attempts.csv) · [Menus](menus.csv) use zero-based condition and repeat indices.

## Integrity, departures and stopping decision

- There were **264 attempted branches**, including three interrupted by process termination. At interruption, 63 development traces were complete. A fourth-repeat branch in each of three sessions had started. One had a valid terminal receipt without a complete trace. Two lacked terminal receipts. We preserved them and executed only the six never-started commands in fresh simulator sessions with the same geometry and order. This departs from the one-session-per-condition design. All three affected menus are excluded in the 21-menu sensitivity check. No existing attempt was replaced. Across the three phases, 261 complete traces replayed 58,410 PLACE commands exactly. Physical results include 80 seats, 181 failures, one partial seat and two unknowns.
- The 46 earlier start rankings replayed exactly. Reversing the new sensor read order changed zero of 5,040 training and 5,400 development decisions. A maximum development score difference of 1.19 × 10⁻⁷ affected 156 triples and stayed within the 2 × 10⁻⁶ tolerance. [Replay](replay.json) · [Test results](tests.txt)
- The archive had no lift or arrival failures in 180 records. Starting joints did not vary. The common DINOv2 transport head therefore cannot establish transport discrimination. All fresh tests used the right station. Each archive station/command cell had 24 training and six development pickups.
- Updates and data access were matched for the primary comparisons. Active parameter budgets were approximate. The two-coordinate B residual had 6,966 trainable parameters versus 7,731 for the direct head. The direct head globally pools the same visual patches. The archive map retains spatial patches. The direct comparison cannot isolate the effect of rereading alone. The control named `no_archive` bypasses the added forecast while retaining the old baseline. Use `outcome` for the direct model without a grip forecast. Sequential B removes the archive loss and stops the gradient to archive targets together. It does not isolate a zero archive weight with the task gradient still flowing.
- The independent retention, nuisance and confirmation gates remain unopened. No model passed both development screens or beat v3. The paired variance against v3 was zero here, so the [sample planning formula](../../REVISEWAM_ARCHITECTURE_MASTER.md#s17-2) cannot give a useful confirmation size. Keep this batch closed. Before another fit, test whether the pre-choice image and the executor's separately recaptured localization image describe the same actionable start. Use fresh development conditions with a predeclared comparison of shared versus recaptured RGB. Preserve all failures and verify repeatable alternative wins before spending a confirmation budget.
