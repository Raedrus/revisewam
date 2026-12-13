# Revising grasp forecasts from pickup practice for downstream placement

*ReviseWAM · Conference manuscript draft · Simulation study*

## Abstract

A pickup that survives transport can still obstruct placement. Can practice without a receiving rack improve a grasp choice made before contact? We evaluated a robot that stores measured grip codes from 54 rack-free pickups and uses a visual distance check to decide when to replace an existing grip forecast. A separate calibration step used 12 rack-present image pairs. In a prospective simulation with 36 independent reset draws and 1,944 executed alternatives, the policy seated the tab on 448 of 648 menus across each of three frozen seeds. Mean first-choice seating rose from 56.1% to 69.1%, a paired increase of 13.0 percentage points (95% interval 9.7 to 16.3). The policy retained all 317 baseline successes in four designated conditions per seed. Always retrieving produced 11 more seats overall while losing 26 of those successes. Three simpler gated controls reproduced every candidate choice. The evidence supports selective forecast substitution in this setting. It leaves open whether local grip retrieval is necessary and how a robot should discover which component to revise.

## 1. Introduction

The same tab can survive a lift and a carry in several different grips. Which grip permits placement depends on where the fingers will meet the receiving guides. A policy that predicts transport alone therefore has little reason to distinguish two successful pickups with different downstream consequences. A policy that scores a measured grip at the destination faces a timing problem. By then the robot has committed to a pickup.

We study whether a robot can change this earlier commitment using experience collected away from the rack. The robot practices a familiar skill under a changed pickup preparation, reads the resulting grip with a previously learned model, and stores that prediction target alongside the initial visual observation and commanded offset. When a subsequent pickup resembles practice, the robot can substitute these targets for forecasts that were learned under prior conditions. The same placement model evaluates the resulting grip against the rack visible in the new scene.

We test a deliberately narrow decision. A human selected the forecast as the component to revise after development experiments localized repeated placement failures. The robot decides whether to use the revised forecast for each subsequent start. A useful policy must both correct mistakes on the practiced preparation and preserve successes elsewhere. We test this joint requirement on fresh reset draws, compare simpler ways to use practice, and separately measure what happens if the robot retrieves on every start.

## 2. Related work

Sharma and Kroemer learn [relational preconditions for manipulation skills](https://proceedings.mlr.press/v155/sharma21b.html). Mishra et al. compose [skill distributions for long-horizon planning](https://proceedings.mlr.press/v229/mishra23a.html). Our experiment holds the skill sequence and controllers fixed and changes the grip prediction that links two stages. Pari et al. combine learned visual representations with [local regression of demonstrated actions](https://arxiv.org/abs/2112.01511). Here each memory value describes the consequence of a candidate action, leaving the current fixture to determine that action’s utility. We use [DINOv2](https://arxiv.org/abs/2304.07193) for frozen visual features. The contribution under test is whether this use of recorded consequences supports selective revision in a tightly controlled manipulation task. Nearest-neighbor regression and visual feature extraction are established tools.

## 3. Forecast revision

### 3.1 The frozen interface

At the beginning of an episode, the robot receives workspace and wrist RGB and nine measured joints. Camera calibration, forward kinematics and a finite set of known destination stations supply the geometry priors. The current nest is localized from RGB. For each signed pickup offset $u$ in $\{-12,+12,+32\}$ mm, the original world model estimates lift and arrival probabilities. A grip forecaster $G_0$ predicts a four-dimensional code for the hand at arrival. A fixture encoder $V$ reads the destination crop, and a scorer $Q$ assesses compatibility with that grip. We rank commands by

$$
s(u)=p_{\rm lift}(u)\,p_{\rm arr}(u)\,\sigma\big(Q(\hat c(u),V(I_{\rm nest}))\big).
$$

Ties favor the first offset in the stated order. Earlier placement experience trained the grip reader $R$ and placement model using placement outcomes. The reader made it possible to assign grip targets retrospectively to pickup records without a placement outcome. The three historical v3 checkpoints and the complete motor routines remain frozen here. We make no claim that this historical learning pipeline was label-free.

### 3.2 Practice and memory

The historical bank contains 24 records per offset from the right station. New practice comprised six distinct rack-free resets with level support and 16 mm clearance, three offsets, and three repeats per offset. For each reset and offset, $R$ reads the arrival wrist image and four samples of the two finger encoders with their sum. We average the three resulting codes. Thus 54 pickups supply six new keys per command. Each command has a 30-entry bank. The practice records contain no placement trials. The current reader sees no future hand during action selection.

For each start, we resize the two pickup crops to 128 × 128, then to 224 × 224 for the frozen ViT-S/14. We pool nonoverlapping 4 × 4 blocks in the 16 × 16 patch lattice. Each view yields 6,144 values. We normalize each flattened view separately and divide their concatenation by $\sqrt{2}$. The distance $d$ is squared Euclidean distance in this space.

Let $d_p$ and $d_h$ denote the minimum distances to the six new practice keys and 72 historical keys. For a query with $d_p\leq\tau$ and $d_p<d_h$, we estimate each grip by averaging the three closest values in its command bank. Equal distances at the third position share the remaining mass uniformly. Otherwise the forecast is $G_0$. All commands use the same routing decision. We fix $\tau=0.02148059784368298$, the maximum nearest-practice distance on 12 independent rack-present calibration image pairs. These images cover both guide orders at the practiced preparation. The exported rule reproduces the radius from those images alone. The earlier development study also executed 36 calibration pickups for a different selector. We disclose that historical cost separately. Calling the entire pipeline rack-free would conceal this visual calibration.

### 3.3 Controls

We compare the frozen incumbent, each fixed offset, unconditional retrieval, archive-only retrieval, and a control replacing new codes with historical forecasts. The latter maps each new code to the closest archived measured code and reuses the corresponding old forecast. It still uses measured practice grips to select matches. A per-command practice mean tests whether local neighbor identity matters. Frozen linear residuals use either practice only or practice with archive replay. Other controls change the representation or training set. The same gate isolates the effect of substitution from that of fitting.

Two alternative radii use the largest leave-one-reset-out nearest distance among the six practice keys and that distance multiplied by 7/6. Both are diagnostic heuristics. Three previously trained students predict either the hand code or placement scores, with or without an auxiliary grip objective. These students differ in training experience from the memory. We report their behavior for context. All pre-contact arms share the same executed alternatives and predicted transport. A separate retrospective calculation inserts actual arrival codes after execution, and a hindsight reference counts menus with any seat.

## 4. Prospective test

We evaluated a simulated Franka Panda placing a keyed 90 × 24 × 12 mm tab in a 142 mm right-hand fixture. Guide order IO uses offsets 24/35 mm and OI reverses them. Each reset draw crosses both orders on a bare surface without a stop, IO with a 0.8 mm stop, both orders with level pads and a 16 mm gap, and IO with the same pads and a 4 mm gap. These are familiar conditions. The held-out variation is reset position and orientation, sampled independently within ±2 mm, ±3 mm and ±4°. The [registered design](../../plans/revision-confirmation.md) fixed the sole candidate, all 22 pre-contact arms, thresholds and order before capture.

Each of 36 independent draws provides six starts. We share one initial camera pair for ranking and initial localization across all alternatives at a start, and require matching initial joints. Subsequent joint feedback and the lift-wrist correction remain live. We rotate the command order over three independently reset repeats. All three commands run in each repeat. The resulting 1,944 attempts supply 648 three-command menus. Multiple model seeds score the same executions. Their predictions do not multiply the sample size.

The study seals all rankings before motion and verifies them in reverse order. It seals measured-grip diagnostics before opening terminal grades. Simulation state supplies scene construction, integrity checks and terminal scoring. A seat requires the keyed orientation, footprint containment, flush bottom, low residual velocity and an open withdrawn gripper after 45 settlement ticks. Partial seats and transport failures count as failures. Menus with no successful command remain in the denominator.

For each draw we subtract v3 successes from candidate successes over 18 menus, average the three seed differences and divide by 18. We report the mean and a two-sided 95% Student interval over 36 draw effects. Promotion requires a positive lower endpoint and, for every seed, at least 36 additional seats, more seats than any globally fixed command, and improvement on at least 23 draws. Four protected conditions permit no loss of a v3 success and require at least one saved success relative to unconditional retrieval. Each 16 mm condition must improve overall and have at least nine beneficial draws with the specified command change, +32 to +12 in IO and +12 to −12 in OI. All other comparisons are descriptive.

## 5. Results

![First-choice seats in the six conditions and the 36 paired draw differences](comparison.png)

*Figure 1. Panel A averages the same three model seeds on the same executed alternatives. Panel B keeps all six conditions and repeats together within each draw. The numerator counts the seated first choices. No seed or repeat acts as a new draw.*

### 5.1 A change in the decision before grasping

Gated retrieval selected the same command across all three seeds on every start. The 448 successes in each seed represent 79, 87 and 87 additional seats over v3. The paired gain averaged 13.01 percentage points (95% interval 9.69–16.34). Gains exceeded losses on 28, 29 and 29 of 36 draws. Each seed lost seven previously successful menus, all on OI 16 mm. The strongest globally fixed offset, +12 mm, seated 275 times. This makes a fixed preference for one grasp an inadequate explanation for the overall result.

| Condition | Retrieved starts / 36 | v3 seats | Gated seats | Always retrieve | Any seat |
|---|---:|---:|---:|---:|---:|
| IO free | 0 | 108 | 108 | 108 | 108 |
| OI free | 0 | 108 | 108 | 108 | 108 |
| IO close | 0 | 55 | 55 | 55 | 67 |
| IO 16 mm | 32 | 5 / 0 / 0 | 45 | 50 | 50 |
| OI 16 mm | 34 | 47 / 44 / 44 | 86 | 88 | 96 |
| IO 4 mm | 0 | 46 | 46 | 50 | 76 |
| **Total** | **66 of 216** | **369 / 361 / 361** | **448** | **459** | **505** |

*Table 1. Each row has 108 menus. Triples give model seeds 0, 1 and 2. One count means all seeds agree. “Any seat” counts menus with at least one successful executed offset. It is an empirical reference using hindsight.*

On IO 16 mm, the switch from +32 to +12 mm increased seating on 18, 21 and 21 distinct draws. On OI 16 mm, the switch from +12 to −12 mm helped on 21, 22 and 22 draws. All 1,944 alternatives reached the destination. Of 934 releases, 572 yielded seats. The remaining 1,010 attempts stalled without release. Transport success alone could not distinguish these placement outcomes.

### 5.2 The cost of protecting prior successes

The four protected conditions contained 317 v3 wins per seed. The gate preserved all of them by retaining v3 on every protected start. Unconditional retrieval lost 26 wins at 4 mm and gained 30 others in that same condition. Its total across the six conditions reached 459/648. Gated retrieval therefore gives up 11 net seats to satisfy the preregistered retention requirement. A task prioritizing only aggregate seating would prefer a different trade-off.

### 5.3 What did practice contribute?

The practice-only ridge, practice mean and historical forecast reuse controls, each behind the same gate, made identical choices to the candidate across all 216 starts and all seeds. A replay-regularized gated ridge achieved 423, 448 and 448 seats. The comparison is consistent with an influence of replay on the first seed, although removing replay also changes effective regularization. Even an archive-only nearest-neighbor policy scored 430, 448 and 448 with different decisions. The results cannot identify local neighbor weighting or new grip values as necessary for this gain.

With calibration derived solely from practice, the leave-one-reset-out threshold admitted 57 of 72 level 16 mm starts and yielded 436 seats. The prespecified scaled threshold admitted 68 and yielded 449. These observations motivate a simpler calibration hypothesis. The locked candidate retained its original radius. The historical direct models achieved 196 seats without auxiliary supervision and 275, 451 and 407 with it. Their differing training budgets prevent a matched comparison of learning architectures.

### 5.4 Remaining failure modes

Of 200 unsuccessful choices, 143 occurred on menus where every executed alternative failed. The remaining 57 had a seated alternative, including 30 on IO 4 mm, 12 on IO close, five on IO 16 mm and ten on OI 16 mm. Inserting measured arrival grips retrospectively into the frozen scorer yielded 455 seats and still only 46 at IO 4 mm. A perfect copy of that particular readout would retain many mistakes. The present comparison cannot distinguish information lost by the reader from an inaccurate compatibility score or variability in execution.

## 6. Scope and limitations

The study tests fresh resets on familiar simulated equipment, one practiced preparation and a fixed three-command menu. The design shares initial imagery across repeats, which controls localization variation and limits generalization to independently reacquired views. The same visual support features may reflect pads, gap, or correlated appearance. The experiment does not isolate these causes. Six practice resets per command yield little evidence about continuous interpolation or local matching across multiple new preparations. The [earlier 10 mm challenge](../revision-selective-20261213/README.md) remains unresolved and was excluded in the prospective design.

The final policy was a secondary arm in an earlier study. We fixed it before this independent sample. Only the v3 contrast has a confirmatory interval. The sample provides no guarantee of retention under new shifts, hardware transfer or superiority to all controls. All interruptions and the small-angle orientation readback are described in the [execution record](README.md). The separate [demonstration](live-demo.mp4) illustrates online selection and carries no outcome label.

## 7. Conclusion

A frozen placement model can use a revised prediction of the grip to change a choice made before pickup. In this experiment, the robot retained every designated prior success while improving both practiced guide conditions. The simplest successful controls suggest that recognizing when to substitute an alternative forecast carries much of the decision value here. The harder question is whether the robot can infer from failure which part of its model needs revision. The current experiment delegates the choice of component to the researcher.
