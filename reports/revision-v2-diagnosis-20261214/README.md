# What the ReviseWAM videos establish

14 December 2026 · Forensic review of the closed 2.0.1 development run · [2.0.2 skill-selection addendum](../../REVISEWAM_2_0_2_PROGRESS_ADDENDUM.md)

**The learned actors produced the movements. We supplied their identities and order.** A training script showed the actors how to move. A different execution process ran the networks without the demonstration code. The handoff logic still required GRASP → CARRY → PLACE. There is no evidence of skill discovery or autonomous scheduling in the videos.

**The most consequential finding is in the training signal.** Every one of the 24 negative conditional completion targets in old Pool B fit came from a withdrawal abort or a reclosed gripper. There were zero examples of a confirmed opening, completed withdrawal, clear gripper and visually observed bad seat. A model can fit this dataset without learning to distinguish a perched tab from a flush one. The visual evidence at the rack is available, yet the scorer barely responds to it.

**Qualification depends on the definition.** The registered initial screen passed on 13 positive visual calls in 42 starts. Applying the subsequent sensor-only completion rule gives 10 in 42, which would fail that screen and reverse the preceding checkpoint ranking. The original receipts remain valid for the narrower test. The results do not certify a robust policy or an autonomous repair.

| Evidence | Result | Scope |
|---|---|---|
| [Motor replay](motor.json) | 28,786 exact dispatched actor steps, including 5,684 in the six videos | Provenance under recorded sensor inputs |
| [New skill selector](progress.json) | 82 of 112 demonstration boundary calls matched, 30 abstentions | Offline prototype. No dispatch |
| [Fixture substitution](fixture.json) | Zero changed choices in 16 menus | Frozen three-seed planner, direct rack path only |
| [Feedback audit](sensor.json) | 794 records, 506 settled image pairs | Sensor records and decisions are separate from [physical grading](scoring-only.json) |
| [Transfer review](../revision-v2-20261214/judge-transfer.json) | 24 starts, five reviewable, two accepted negatives, no accepted positive | Qualification impossible with the available cases |

## 1. Did training create the skills?

The experimenter specified GRASP, CARRY and PLACE, their interfaces, the public goal, pickup bounds and the previous fixed order. The demonstrator supplied labeled trajectories. No algorithm discovered three skills from an unsegmented stream. The [training routine](../../training/revision_v2/imitate.py#L123) used behavioral cloning, joint and pose feedback, perturbed examples and eight-step action and event targets. The teacher never had to run inside the learner at inference.

I reconstructed the initial parameter tensors using each original seed, checked the frozen parent and child weights and reread the training logs. Each actor has 85,972 trainable parameters. All 26 parameter tensors changed in each initial fit. The second pass retained every GRASP and CARRY parameter and changed all 26 PLACE parameter tensors. It used 28 learner trajectories with teacher corrections in addition to the original 140 expert examples from 20 draws. The updates were 7,000 per parent actor and 2,400 additional PLACE updates. These are offline supervised fits. The old-task qualification and comparison trials did not update them. [Parameter and training audit](actor.json)

| Skill | First logged arm error | Parent final arm error | Behavior supplied by us |
|---|---:|---:|---|
| GRASP | 18.70 mrad | 0.35 mrad | RGB pickup localization, contact-goal coordinates and bounds |
| CARRY | 23.11 mrad | 0.38 mrad | Public station, calibrated wrist features and an endpoint correction fitted by ridge regression on expert readings |
| PLACE | 24.55 mrad | 0.45 mrad | Station, task-specific goal encoding, opening measurement, abort limits and settlement |

Those errors are training-set imitation errors. The corrected PLACE model finished at 0.55 mrad on the same expert data. Its purpose was to respond to states visited by the learner. The [actor](../../training/revision_v2/actors.py#L81) predicts six local pose increments, a redundant joint correction, a symmetric jaw target and event logits per row. A damped kinematic inverse maps those increments to arm targets. Only the first row is used before observing again. The [executor](../../training/revision_v2/executor.py#L48) applies arm and finger bounds and sends position targets to the simulated robot. The network controls finish events. The observed limit aborts came from the executor.

### Why the motion looks smooth

The policy imitates smooth trajectories, corrects them with measured joints at 30 Hz and uses a simulated position servo. Most action images refresh at 10 Hz, with additional boundary exposures. The [single-trial renderer](../../training/revision_v2/demo.py#L53) and [comparison renderer](../../training/revision_v2/decision_video.py#L100) hold the latest frame between exposures at 30 video frames per second. They also hold titles or final views. They do not synthesize intermediate motions. Two qualification clips use native imagery, the other four use recorded crops. After withdrawal the actuator holds the last command for 45 ticks.

I verified each video digest and its linked action and trial receipts. I then reran all 48 comparison alternatives and four other featured trials in an [isolated copy of the policy](../../training/revision_v2/isolation.py#L32) with no simulator, grader, teacher or scripted task routine. The replay checked the original observation bytes, all 152 output values per dispatched decision, and all nine actuator targets. It reconstructed the pickup frame from reset RGB and measured joints. All 28,786 dispatched decisions matched exactly. That number excludes 2,160 settlement hold ticks and four unused proposals that tripped a guard. The ten featured executions are included once. This verifies the policy path on recorded inputs. It does not independently regenerate the physics or re-render the video.

| Stage | Dispatched rows | Mean measured step per arm joint | Arm clamps | Jaw clamps |
|---|---:|---:|---:|---:|
| GRASP | 12,979 | 2.95 mrad | 28 | 1,441 |
| CARRY | 5,991 | 4.04 mrad | 0 | 0 |
| PLACE | 9,816 | 4.14 mrad | 16 | 1,135 |

Clamps here count rows with a difference above 10⁻⁶ in the respective SI unit. Each stage within each trial had distinct arm targets at every dispatched tick. The 52 trials overlap several purposes and are unsuitable for an aggregate performance estimate.

The [physical controls](../revision-v2-20261214/audit_only/skill-comparison.json) show the limits of the motor claim. The selected actors seated 4/16, time-indexed demonstration replay 5/16 and the scripted teacher 8/16. Replacing one skill's visual evidence with a fixed example gave 4/16 for GRASP, 1/16 for CARRY and 0/16 for PLACE. Only two independent draws contributed. GRASP masking also replaced localization. These controls establish no general motor advantage over replay.

In the [choice experiment](../../training/revision_v2/choice.py#L113), the planner sealed a pickup preference before contact. The collector executed each scheduled candidate separately. The video border identifies the precommitted choice. Five of those 16 chosen alternatives passed physical checks, compared with four for constant +12. The choice was a pickup parameter. The three networks always ran in the supplied order when the prior handoffs passed.

## 2. What is special about the recurrent memory?

The phrase “independently predicting policy memory” describes a shortcut in the original imagination code. The real actor advances a 40-coordinate GRU and appends 24 directly constructed coordinates from pose, motion, fingers and reference context. The [action transition](../../training/world_model/models_v2.py#L58) predicts a change to all 64 from the previous state, issued command and goal. It shares a network with joint, tip, gap and event predictions. There is no separate independent memory network or assumption of statistical independence. The imagined decoder consumes that predicted state without asking the original GRU how it would update.

The [design lineage](../../REVISEWAM_2_0_ARCHITECTURE_DESIGN.md#extensions) names [STAP](https://arxiv.org/pdf/2210.12250) for reasoning over skill effects and [TD-MPC2](https://arxiv.org/pdf/2310.16828) for latent dynamics. I found no attribution to either paper for this exact actor-state regression. The implementation uses supervised targets without a temporal-difference critic. Related approaches include [IRIS, Appendix A.3](https://arxiv.org/pdf/2209.00588) and [DIAMOND, Appendix D and Algorithm 1](https://arxiv.org/pdf/2405.12399), which run recurrent policies on imagined observations. They provide precedents for advancing the actor itself during imagination. This audit establishes neither priority nor a novel algorithm.

The [existing validation diagnostic](../revision-v2-20261214/MODEL.md) matters more than a novelty label. Within a single camera exposure, updating the actual GRU from predicted joints and the current visual features improved two-command agreement from 0.57% to 57.48% for GRASP, 2.28% to 57.88% for CARRY and 0.73% to 37.52% for PLACE. A command-blind predictor with the same GRU attained 53.45%, 51.37% and 36.88%. Much of the gain therefore comes from respecting the recurrent update. This post-hoc test used four validation draws per role. It neither solved future-image prediction nor demonstrated better seating. The original planner still uses direct state regression.


## 3. Can the planner reason about the rack?

![Workspace RGB and registered input crops](fixture.png)

IO moves the far pair of guides inward and the near pair outward. OI reverses that arrangement. The two stations use the same destination. In the [scene](../../sim/revisewam_v2/scene.py#L14), guide centers change by 11 mm along the rack. The [camera calibration](../../training/revision_v2/sensors.py#L94) projects that to 17.2–18.4 native pixels, with roughly nine pixels across the guide width. Geometry was used here to describe scale and check visibility only.

**From source to tensor.** The 1280 × 960 front-high camera shows the complete nest. A fixed, public 160 × 104 mm rectangle at the nominal 8.5 mm plane is projected into the image. Its corners are near (821,226), (748,469), (933,524) and (993,273). [Preprocessing](../../training/revision_v2/sensors.py#L217) rectifies that quadrilateral to 384 × 256 and downsamples to 128 × 128. This changes the aspect ratio and leaves about nine horizontal pixels for the guide displacement. The warp cannot recover extra detail. I reproduced all 128 B fit and validation crops byte for byte from their original reset images. The separate workspace pickup crop spans x = 260–620 and misses this nest entirely.

In the 32 validation records, two broad bands around the visible rails occupy 16.6% of the crop and contain 86.3% of paired RGB squared difference. Across-layout RMS difference on distinct draws was 0.0409 on a 0–1 range versus 0.0103 within layout. Before the final resize those values were 0.0416 and 0.0107. The last resize retains most of the measured contrast. These comparisons share four draws and do not yield 24 independent trials.

**The two visual paths differ.** The selector's [fixture encoder](../../training/world_model/models.py) uses four stride-two convolution blocks producing 64², 32², 16² and 8² feature maps. Coordinates enter after those reductions. A 4 × 4 pooled branch and 24 spatial keypoints form a 432-value vector. Projection, normalization and SiLU produce the 32-value fixture code V. One final grid step corresponds to 16 input pixels. This path does not use DINOv2. The [hand reader](../../training/world_model/models_v2.py#L225) combines the arrival wrist crop, four finger differences and corresponding measurements from five ticks, and weighted DINOv2 patches. The live PLACE actor separately consumes new workspace nest and wrist crops, combining global DINOv2 features and a 16 × 16 spatial path.

**Where the signal attenuates.** I substituted the opposite rack from the same nominal draw and pickup intent, holding the measured hand code fixed. I also reversed that intervention. These are interventions on model inputs. They have no assigned physical outcome. Each column below uses the same 32 validation rows. The final placement score is the probability of opening times the probability of successful completion given opening.

| Frozen seed | V across / within distance | Relative change in V | Change in joint score from V swap | From matched hand code swap | From wrist DINOv2 alone |
|---|---:|---:|---:|---:|---:|
| 17 | 2.43× | 0.295% | 0.000135 | 0.350 | 0.350 |
| 29 | 2.96× | 0.405% | 0.000030 | 0.280 | 0.279 |
| 53 | 1.93× | 0.219% | 0.000048 | 0.194 | 0.194 |

Relative change is the RMS difference divided by the RMS activation, including common components. It measures scale, without proving information loss. In all seeds, cross-layout distances exceeded within-layout distances in 24/24 comparisons at every convolution block and at V. The matched change was 13.8–18.6% at block one, 3.2–5.8% at block four and below 0.41% at V. An effect remains distinguishable, but tiny compared with the response to hand evidence. The fixture swap changed no 0.5 placement decision. Substituting the paired hand code changed 12, 10 and 6 of 32 respectively. Swapping only wrist-CNN input gave mean absolute score changes of 0.000004–0.000680. Swapping finger readings alone changed less than 0.0000002 on average for these closely matched pairs. [Layer and score measurements](fixture.json) · [Reader channel substitutions](actor.json)

**The scorer also suppresses small differences.** V and the hand code feed [both the predicted PLACE entry and the final scoring head](../../training/world_model/models_v2.py#L280). Changing only the final direct V input while retaining the original rollout moved joint probability by 0.000005–0.000013. Changing only the predicted rollout moved it by 0.000043–0.000139. These effects need not add. The complete swap changed mean absolute opening logits by just 0.0010–0.0039. Across seeds 27–30 of 32 opening predictions and 23–28 conditional predictions fell below 0.01 or above 0.99. Saturation compounds a weak input effect. It does not explain the tiny logit changes by itself.

**Does that affect planning?** I recovered the exact packet used for each sealed menu. Holding the three predicted grip codes and transport scores fixed, I recomputed the PLACE trajectory, abort mask and scores using the other layout's actual starting image. Baseline CPU replay agreed with every saved choice, with maximum absolute logit difference under 0.000023. No seed and no ensemble choice changed under the swap. The average absolute ensemble utility change was 0.000000598. When all actual starting observations vary, two of eight draw pairs do change choice. That observation alone cannot establish fixture reasoning. This experiment isolates the explicit V path. It cannot eliminate correlated information elsewhere.

**Does live PLACE ignore the camera?** I replayed 5,638 overlapping PLACE steps across 32 directional comparisons and verified the original first action, event logits and state exactly. Replacing just the live workspace sequence by the other trial's at the same relative ticks changed mean arm proposals by 4.57 mrad and per-finger targets by 1.84 mm. Whether an opening was ever requested in the common prefix changed on 5/32 comparisons. Replacing the wrist stream changed that flag on 4/32. The first-step workspace effect was only 0.099 mrad and 0.049 mm. Later frames include different motions and occlusions. This shows responsiveness, without attributing it specifically to the guides or awarding task credit. [Matched actor replay](actor.json)

### A sensitivity check on the dominant channel

I first regenerated every validation wrist DINOv2 tensor exactly. I then shifted one crop by one input pixel left, right, up or down with replicated borders while preserving all other inputs. A wrist shift flipped 34, 33 and 33 out of 128 binary placement decisions, with mean score changes of 0.259, 0.259 and 0.252. The same shifts to the fixture crop flipped zero. A uniform ±1 digital level change across the RGB channels, which does not move edges, flipped only two wrist decisions across 192 checks and zero fixture decisions. [Perturbation results](sensitivity.json)

The 100/384 wrist flips reuse 32 rows and three fits. A spatial shift can resemble actual slip. These changes establish sensitivity and motivate separating camera registration from finger-relative motion. They do not prove that natural camera jitter caused a specific miss.

### What did Pool B teach?

| Offset at 13 mm height | IO fit opens / seats, out of 12 | OI fit opens / seats, out of 12 | IO validation opens / seats, out of 4 | OI validation opens / seats, out of 4 |
|---|---:|---:|---:|---:|
| −12 | 2 / 0 | 12 / 2 | 2 / 0 | 4 / 1 |
| 0 | 12 / 8 | 12 / 12 | 4 / 3 | 4 / 3 |
| +12 | 12 / 5 | 1 / 0 | 4 / 2 | 0 / 0 |
| +32 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

There is real signal for fixture-dependent opening. Of 48 paired fit comparisons, 21 differ on opening and 11 on completion. For each signal, I evaluated the four combinations of the two measured hands and two fixture codes. Averaging the effect of changing hands across both fixed fixtures gave the correct direction on all 21 opening contrasts and all 11 completion contrasts for every fit. In validation the opening effect had the correct direction on just 3, 2 and 2 of six discordant pairs. The hand's strong training correlation does not transfer reliably. The fixture effect sometimes points correctly but is too small to control the decision. Actual hand and view differences are confounded across separate executions.

The [training objective](../../training/revision_v2/fit.py#L130) gives R and V the opening and conditional completion losses. Auxiliary entry, withdrawal, wrist and endpoint supervision runs through a detached R and V. There is no explicit pressure for a guide representation to explain how the same hold interacts with different fixtures. The missing hard negatives below make a hand-dominated shortcut particularly easy. This evidence supports testing a different fusion and supervision strategy. It does not identify a single defective convolution or justify discarding DINOv2.


## 4. Why feedback qualification failed

### Four different observations were being conflated

1. A command asked the jaws to open.
2. Encoders confirmed an opening. This proxy cannot prove that the tab left the fingers.
3. A settled image looked like a seat. The gripper may have closed again.
4. The object physically seated and the gripper finished clear. The physical check is reserved for external scoring.

The [original feedback code](../../training/revision_v2/feedback.py#L55) tests whether a measured gap ever reached 45 mm after a request and whether the tip finished at least 90 mm high after withdrawal. The [qualification counter](../../training/revision_v2/qualify.py#L23) used the visual task value from that code. The [later sensor rule](../../plans/revision-v2-development.json) also requires a final encoder gap of at least 45 mm. [Training](../../training/revision_v2/dataset.py#L55) and [development choice scoring](../../training/revision_v2/probes.py#L20) already include this correction. Physical grades did not supply the revised calculation.

![Measured gaps through settlement](jaws.png)

| Cohort | Initial visual wins | With final clearance | With uninterrupted opening | Independent full passes |
|---|---:|---:|---:|---:|
| Validation bc05 | 9/28 | 6/28 | 6/28 | 6/28 |
| Validation bc06 | 7/28 | 7/28 | 7/28 | 7/28 |
| One-time bc05 qualification | 13/42 | 10/42 | 9/42 | 10/42 |

The [declared selection order](../../plans/revision-v2-policy-controls.json) prioritizes visual wins among eligible candidates. Both remain eligible under the final-gap calculation. The ranking would change to bc06. They were tested on disjoint four-draw panels, so this does not establish that bc06 is better. No reselection was performed. None of the downstream models has been requalified under another policy.

For the selected policy, 42 lifts and arrivals led to 16 measured openings. Three opening attempts aborted during withdrawal. Of the 13 visually positive withdrawals, three OI −12 trials ended at 14.34, 0.32 and 23.06 mm. The final requested total gaps were 14.34, 0 and 23.06 mm. The commands themselves drove the reclosures. The independent evaluator found the objects correctly seated but the grippers failed clearance. One other trial temporarily dipped below 45 mm and recovered. Uninterrupted opening is a sensitivity analysis, stricter than the later final-gap rule.

The [original screen](../../plans/revision-v2-acquisition.json) requires at least 24% visual wins per start. Ten of 42 is 23.81%, below the required 11. The supplemental known-release precision would also move from 13/16 to 10/16, below 75%. The original tests correctly applied their visual definition. Claims about a fully qualified task controller need narrowing. The [skill gate](../../training/revision_v2/skill_audit.py#L73) separately checked for any response to masking and enough withdrawals per layout. It did not require physical superiority to a time replay.

### The learning target has a missing failure class

| Branch among measured openings | B fit | B validation | Final comparison |
|---|---:|---:|---:|
| Completed visual seat with clear gripper | 27 | 9 | 6 |
| Positive visual call but reclosed jaws | 10 | 4 | 8 |
| Aborted withdrawal after opening | 14 | 5 | 4 |
| Clear withdrawal with an observed visual miss | **0** | **0** | **0** |
| Total measured openings | 51 | 18 | 18 |

This table keeps confirmed opening separate from a rejected or unobserved release. The remaining 45 B fit attempts and 14 B validation attempts withheld opening. The comparison included 29 withheld and one contradictory event. The latter requested 45.89 mm but reached only 38.46 mm during PLACE, so its opening target is unknown. The six physical passes across all 48 alternatives include the five picked by the core. [Commands and limit events](causes.json)

The “seat given opening” target is really completion under the current withdrawal policy. Every observed negative after opening in both B partitions can be attributed to an actuator or withdrawal failure. A future geometric seating head needs its own eligible negatives and a separate execution outcome. Preserve end-to-end zeros for known failures.

### The transfer screen could not pass

The [transfer protocol](../../plans/revision-v2-development.json) crossed two independent draws, two layouts, three support configurations and two pickup intents. Qualification required at least 16 jointly known reviews, at least three positives and three negatives, at least 80% coverage and 90% agreement, and zero false seats against the blind visual reference.

| Support condition | Starts | Failed lift | Rejected arrival | Withdrawal limit | Reviewable |
|---|---:|---:|---:|---:|---:|
| Level support, 4 mm stop gap | 8 | 1 | 3 | 1 | 3 |
| Level support, 16 mm stop gap | 8 | 0 | 4 | 3 | 1 |
| Raised support, 16 mm stop gap | 8 | 0 | 7 | 0 | 1 |
| Total | 24 | 1 | 14 | 4 | **5** |

Every +32 attempt stopped before PLACE. All five withdrawals came from the 0 mm request. Even a perfect five for five could not meet the total or the class minimums. All four transfer limit stops came from five consecutive excessive jaw proposals, ranging from 45.01 to 64.20 mm **per finger** against the 40 mm limit. The executor withheld the fifth proposal. Across old B, 22 of 23 withdrawal limit stops were jaw-only under the same check. Do not remove the guard.

![Wrist RGB and the actual endpoint fit](handoff.png)

The [arrival test](../../training/revision_v2/handoff.py) finds the largest orange contour, takes its vertical extrema on a common image column and fits a horizontal 90 mm span with ±6 mm endpoint heights. It rejects inferred center offsets beyond −20 to +10 mm relative to the tip. Remaining checks use fingertip height, gap and position. The nominal 29/19 mm focal lengths, 36 mm aperture and bracket match the [camera definitions](../../sim/cameras.py#L10). That source check cannot verify rendering calibration under every pose.

I reproduced every audited decision. All 14 transfer sensor faults were out-of-domain depth fits. Only one of the 14 could enter the permitted interval when moving the two endpoints independently by up to one pixel. In the +32 cases the apparent silhouette shrinks substantially. The fixed workspace view also suffers arm occlusion. The horizontal-length assumption can confound tilt, visibility, grip location and depth. The data do not identify which physical cause dominates. In particular, a sensor fault is neither evidence of a drop nor a valid placement start.

The same problem predates the judge. Of 224 rack-free A attempts, all 112 free pickups reached valid handoff. With 4 mm support, 8 stopped before the handoff check and 32 of the 48 remaining were rejected. With 16 mm support, 33/56 were rejected. The 65 missing arrivals comprise 56 invalid depth estimates and nine contour-size or frame failures. Thus the forecast archive disproportionately loses precisely the supported cases it is supposed to learn. The transport model's carry-entry and arrival factors had no observed negative class after a valid lift and fall back to constants. [Original mask and calibration report](../revision-v2-20261214/MODEL.md)

### The reviewer abstained for a substantive reason

![Blind reference, frozen reviewer and independent physical verdict](judge.png)

The [frozen judge](../../training/revision_v2/visual_judge.py#L13) compares thresholded orange silhouettes in two crops resized to 144 × 96. For each of eight stored positives, it takes the worse soft-IoU distance between the two views, then the best common template. Distances ≤0.15 mean seat, ≥0.45 mean miss, and the interval between means unknown. It does not reason explicitly about the bottom surface, motion, key orientation or gripper clearance.

The pilot’s anonymous reference was a single assistant's visual review, with identities withheld. The automated judge itself needs no human at runtime. The old disjoint validation achieved 24/24 agreement and physical correspondence, but all 16 negatives had **zero orange area in the near crop**, yielding distance 1.0. Eight positives scored 0.0078–0.0300. This was an easy separation. It did not exercise near-seated failures.

On transfer, the [sealed blind reference](../revision-v2-20261214/judge-transfer.json) called three seats and two misses. The automated judge accepted the two misses and abstained on all three apparent seats. That is 2/5 coverage, 2/2 agreement on accepted cases and 0/3 accepted blind positives. IO coverage was 2/3 and OI coverage 0/2. Across all starts only two of 24 reached an accepted review. The two negatives again had no orange pixels in the near crop.

| Blind apparent seat | Near / top distance to common template | Excess beyond tolerated footprint | Bottom height spread | Independent verdict |
|---|---:|---:|---:|---|
| OI, first | 0.267 / 0.199 | 7.55 mm | 6.94 mm | Miss |
| OI, second | 0.240 / 0.108 | 4.18 mm | 6.62 mm | Miss |
| IO, third | 0.286 / 0.215 | 8.00 mm | 6.96 mm | Miss |

The ruler here is the independent [terminal evaluator](../../training/fixture_seat_evaluation/terminal.py#L26). It allows 0.5 mm lateral tolerance and 1.5 mm bottom height spread. All three failed both tests. The near camera supplied the worse distance for all three. The second would even pass the positive cutoff in the top camera alone. Treating these abstentions as successes would have introduced false positives. Physical grades stayed outside the reviewer, selection and fitting. This panel contains no actual successful transfer seat, so it cannot estimate transfer sensitivity.


## 5. Can the world action model choose a skill from perceived progress?

**The filmed system cannot.** In addition to the executor's fixed loop, the [policy worker](../../training/revision_v2/policy.py#L68) rejects an out-of-order actor. A learned finish signal tells the executor when to check the handoff. It does not choose the successor.

I made this an explicit [2.0.2 requirement](../../REVISEWAM_2_0_2_PROGRESS_ADDENDUM.md) and built a [separate offline selector](../../training/revision_v2_progress/model.py). Its query contains four RGB crops in constant order and five measured joint vectors. No stage, clock, previous option, fixture, support or teacher label is supplied at inference. Demonstrator skill labels identify training transitions. The three-neighbor option model predicts a distribution over successor measurements and backs up the value of an open, withdrawn hand over three skill decisions. It can abstain. STOP ends motion and does not declare a seat.

The [development plan](../../plans/revision-v2-progress-shadow.json) uses only `demo_fit`. Twelve draws supplied the transition bank, four calibrated distance support and four checked it. This is an internal split for this prototype. The original actors previously trained on all 20 demonstration draws. No comparison, review or qualification result trained the selector.

| Query from shuffled demonstration records | GRASP | CARRY | PLACE | STOP | Total matching calls |
|---|---:|---:|---:|---:|---:|
| Full sensor forecast | 28 | 15 | 12 | 27 | 82/112 |
| RGB-only forecast | 26 | 14 | 11 | 27 | 78/112 |
| Joint-only forecast | 28 | 16 | 15 | 26 | 85/112 |
| Shuffled successors | 22 | 25 | 25 | 27 | 99/112 |
| Direct nearest entry | 28 | 28 | 28 | 28 | 112/112 |
| Always choose GRASP | 28 | 0 | 0 | 0 | 28/112 |

Of the 30 full-model abstentions, five lacked entry support and 25 had support but no positive forecast value. None of the 112 queries supported two options. At 84 additional mid-skill observations the model always abstained. This is an entry model, unsuitable for mid-motion switching. On the recorded skill, mean endpoint tip errors were 14.39, 1.02 and 0.39 mm for GRASP, CARRY and PLACE. Shuffling successors increased those errors to 237.34, 75.29 and 68.78 mm, yet **improved boundary agreement**. The model lacks the requested grasp parameter in its endpoint estimate. More importantly, matching a teacher call and forecasting release are different objectives. A demonstration can legitimately execute PLACE and then withhold release. These data cannot show that the forecasts improve choice. [All calls, support and endpoint errors](progress.json)

I then ran the unchanged selector on existing actor records as a post-closure diagnostic. The 48 comparison trials supplied 188 entry or withdrawal boundaries. The selector returned 42 GRASP, 27 CARRY, 20 PLACE, 35 STOP and 64 abstentions. The [adapter](../../training/revision_v2_progress/controller.py) used the selected option to initialize the corresponding frozen motor actor. The separately supplied public pickup request entered only after selection. All 89 non-stop motor proposals matched all 152 values in the corresponding logged first output. The setup provided boundary **times** for this test, without telling the selector which stage was present. The offline code cannot actuate the robot. [Command comparison](progress-commands.json)

The direct classifier matched the fixed executor at all 188 ordinary boundaries. The forecast selector matched all four boundary calls on only seven of the 48 trials. Four trials did not reach withdrawal. It also chose PLACE at all 14 blocked transfer arrivals and CARRY at the failed lift. The forecast variant abstained at **all 76 transfer queries**, including the ordinary ones. Of those 76 queries, 75 had no supported option and one had no positive continuation value. No positive claim about anomaly handling follows. A qualified selector must recognize progress and determine whether the intended action is feasible. [Post-closure transfer replay](progress-transfer.json)

## 6. Recommended implementation order

1. **Repair the action and feedback contract first.** Use one shared sensor-event function for validation, qualification, targets and task reports. Log requested, confirmed, sustained and final openings separately. Keep known withdrawal failures as task failures. Distinguish a geometric miss from failure to remain clear. Preserve the limit guard. Test a bounded jaw output and explicit post-release supervision on assigned motor-training data, with GRASP and CARRY held fixed. Re-run qualification on fresh draws with predeclared thresholds. Do not promote bc06 from this review.
2. **Repair observability of the handoff.** Estimate hold geometry and visibility jointly from the wrist sequence, fingers and synchronized workspace evidence where visible. Check silhouette truncation, common-view consistency and motion over time. If both endpoints cannot be observed, preserve uncertainty. Compare with the existing horizontal fit across all supported states. Do not just widen the depth interval.
3. **Qualify the reviewer on informative cases.** Allocate disjoint visual-review examples for clear seats, perches, lateral escapes, occlusions, held tabs and empty racks. Measure coverage and false positives by mode as well as pooled. Verify sufficient eligible and mixed cases before spending a downstream cohort. Use independent blind image decisions and keep simulator scores behind the audit boundary. Preserve unknowns. No threshold is chosen from these five transfer images.
4. **Test a focused vision change.** Keep frozen DINOv2 for context. Preserve aspect ratio and local edges in the calibrated nest view, retain dense feature locations before the 8 × 8 reduction and encode relative positions of visible guide edges, fingertips and tab. Use a normalized hand–fixture interaction in the scorer with separate opening, withdrawal/clearance and conditional visual seating targets. Train paired contrasts from eligible sensor labels across matched holds. Test registration perturbations that preserve physical relationships separately from genuine tab shifts. Compare current V, changed V alone, changed fusion alone and both with identical actions, data and seeds. Require directed changes on held-out discordant pairs, calibrated probabilities and improved first choices. A larger representation distance alone earns no claim.
5. **Test genuine skill decisions.** Use the [progress contract](../../REVISEWAM_2_0_2_PROGRESS_ADDENDUM.md) with scrambled initial progress, failed and partial handoffs and matched feasible alternatives. Compare the direct classifier, fixed sequence and action-conditioned selector. Only after the component is qualified should a repair compete against retaining or changing it on independent draws.

The priority is the jaw and completion contract. It explains the negative conditional labels and affects checkpoint selection. A larger vision model would leave both problems intact. This work does not certify M5, autonomous revision, continuous control superiority or a research breakthrough.

## Audit trail

No Isaac Sim run, teacher query, motor retraining, threshold change to the existing system, checkpoint replacement or confirmation access occurred. The only new fitted component is the offline empirical selector and its demonstration-only support calibration. The audit used post-closure records for diagnosis. No diagnostic result was written into the original evidence set. The [sensor audit](../../training/revision_v2_audit/feedback.py) writes its sensor results first. A separate scoring function subsequently reads the sealed terminal states. The shadow selector and all inference comparisons exclude those states.

The combined test suite passed 84 tests, including four new synthetic checks on the progress selector. In a constructed state with two supported options, exchanging their predicted successors reversed the selected option while the direct classifier stayed fixed. This is a software test. No such ambiguous supported state was available in the demonstration check.

The following commands reproduce the diagnostic outputs from the local archive, including the pinned DINOv2 weights and CUDA actor runtime. Run them in the original lab environment from the project root. The portable checks at the end need no GPU. The compact hash file covers the sibling evidence and source. The original release has its own manifest.

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m training.revision_v2_audit.provenance
python -m training.revision_v2_audit.feedback
python -m training.revision_v2_audit.causes
python -m training.revision_v2_audit.fixture
python -m training.revision_v2_audit.actor
python -m training.revision_v2_audit.sensitivity
python -m training.revision_v2_audit.figures
python -m training.revision_v2_progress.shadow
python -m training.revision_v2_progress.deployment_probe
python -m training.revision_v2_progress.commands
python -B -m pytest -p no:cacheprovider -q training/revision_v2_progress/test_progress.py training/revision_v2/tests
python3 -B training/revision_v2_audit/verify.py
python3 -B handoff/check_v2.py
sha256sum --quiet -c reports/revision-v2-20261214/SHA256SUMS
sha256sum --quiet -c reports/revision-v2-diagnosis-20261214/SHA256SUMS
```

