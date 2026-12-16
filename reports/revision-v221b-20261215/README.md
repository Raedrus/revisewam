# ReviseWAM 2.2.1 · Candidate B opportunity screen

**The useful grasp reverses reliably. The standalone RGB reviewer failed the clean-result rule.** A pre-pickup decision can matter on this task. The current experiment assigned each grasp and ran the frozen learned skills. It gives no credit for a WAM choosing the grasp, routing skills, learning from a new constraint or deciding which model to repair.

[Watch seven paired executions](seven-grasps.mp4) · [All 112 starts](starts.csv) · [Fixed actions](fixed-actions.csv) · [Registration](../../plans/revision-v221b-candidate-b.json) · [Verification](../../handoff/V2_2_1B.md) · [Separate dynamics results](../revision-v221b-world-20261215/README.md)

## The decision that matters

| Offset and height in mm | IO sensor seats | OI sensor seats | IO physical credit | OI physical credit |
|---|---:|---:|---:|---:|
| −12, 13 | 0/8 | **8/8** | 0/8 | **8/8** |
| 0, 13 | 0/8 | 0/8 | 1/8 | 0/8 |
| +12, 13 | **8/8** | 0/8 | **8/8** | 0/8 |
| +12, 17 | **8/8** | 0/8 | **8/8** | 0/8 |
| +22, 13 | 0/8 | 0/8 | 0/8 | 0/8 |
| +32, 13 | 0/8 | 0/8 | 0/8 | 0/8 |
| +32, 17 | 0/8 | 0/8 | 0/8 | 0/8 |

All four reset parents showed both directions in both repeats. The same two offset pairs also passed when every reset had to match every sibling. All 112 resets passed both matching tests. The best fixed command scored 8/16 across the balanced layouts. The hindsight envelope scored 16/16, leaving 50 percentage points of room after granting the fixed actions all unknowns. The minimum was 25 points. A lookup using layout identity from the experiment and the other three parents also scored 16/16. **Neither 16/16 is a learned result.** The lookup is a warning that a simple visual classifier could be sufficient. A future model must compete against a direct sensor-only alternative with the same seven actions.

![Every assigned attempt](opportunity.png)

All 112 attempts achieved lift, CARRY and entry to PLACE. Only 32 requested and achieved opening and a clear withdrawal. In the reversed pairs, the losing grasp never requested opening. The decisive contrast concerns release under this policy. It cannot by itself establish fine flush-versus-perch reasoning. Seven eligible clear misses were all at the center grasp. There were 109 settled withdrawals, two withdrawal-limit aborts and one withdrawal timeout. All three early exits remained in the denominator and received no invented physical verdict.

## What the reviewer got wrong

The five registered sensor checks passed. [The locked sensor analysis](sensor-verdict.json) recorded 24 credits, one unknown and 87 known failures. The reviewer made a definite call on 20/21 eligible IO withdrawals and 11/11 eligible OI withdrawals. IO had 16 eligible seats and four clear misses, OI had eight and three. All 31 definite eligible calls agreed with the [independent scorer](independent-score.json). The sample is too small for deployment qualification.

Across **all 109 settled images**, including trials without an opening, the raw reviewer called 26 seats, 82 misses and one unknown. The independent scorer found **25 physical seats in 112 assigned trials**. It confirmed all 24 task credits. Three outcomes explain the difference.

| Group, layout, first repeat | Raw RGB | Final finger gap | Independent task score | Sensor task credit |
|---|---|---:|---|---|
| 1, IO | Unknown | 80.00 mm | Seated | No |
| 2, IO | Seat | 4.06 mm | Failed clearance | No |
| 3, OI | Seat | 4.05 mm | Failed clearance | No |

All three were centered grasps at 13 mm. In the two false calls, the tab passed the independent checks for footprint, orientation, flushness and stability. The tip had withdrawn more than 90 mm above the table, but the gap was far below the required 45 mm. The original event reducer required opening and rejected both before credit could be awarded. The [optical diagnosis](reviewer-diagnostic.json) reproduced all raw calls. All clear cases had both outlines, including the abstained seat. That abstention came from the broad image classifier.

The [protocol](../../REVISEWAM_2_2_1B_PROTOCOL.md) and registration rule out a clean result if there is any false seat. The two raw errors stand even though the full task signal avoided both. No reviewer, threshold or event definition was changed after scoring. [All three discrepancies](disagreements.json) are shown below.

![Disagreements with independent scoring](disagreements.png)

## What was held fixed

Four new parent groups × two layouts × seven goals × two fresh repeats yielded 112 starts. We used free pickup, the original 2.1 BC05 GRASP and CARRY, the three-member P1 PLACE policy, its original handoff and the frozen RGB reviewer. IO and OI keep their original guide positions and share a visible central finger obstruction. Candidate A had a different preparation, motor version and fixture. Differences between the two studies cannot isolate a causal effect of the obstruction.

Each start used its own pre-motion RGB. On all four parents the median between-layout RMS distance in the 128 × 128 rack crop was 10.47–10.56 pixel levels versus 2.45–2.97 within layout. This establishes available visual contrast. A trained policy's use of that contrast remains untested.

![Actual reset observations](rack-views.png)

The [assignments](assignments.json) fixed the movie before motion. It shows the first repeat of all seven goals from group 1, both layouts side by side, at 2× playback. At about 14 seconds the −12 mm result favors OI. At about 42 seconds the +12 mm result favors IO. The centered IO example includes the uncredited physical success. The [chapter manifest](seven-grasps.json) binds all 14 recordings.

## Audit and decision

[Verification receipt](verification.json) · 498 tests passed across the 2.0 through 2.2.1 suites. The independent replay and full archive verification are separate checks.

- All 112 starts have signed source records. The policies made 60,032 calls. Two proposals were vetoed. Of 64,935 verified setter writes, 60,030 were active targets and 4,905 maintained the last target for settlement. The guard recorded 3,399 calls with a clamp. The checks reproduced actor proposals, bounded targets, applied targets, handoffs and reviewer responses. These readbacks prove what was commanded. They make no claim of exact physical joint tracking.
- The [motion authority](authority.json) and [schedule](assignments.json) preceded collection. [Readout code](readout-authority.json) was locked while blinded collection was in progress. Each optical response preceded its external snapshot. After [roster closure](blind-lock.json), the shuffled replay process stopped after 104 immutable per-trial records. It resumed by checking those records and replaying the remaining eight. No simulation was repeated. The sensor decision was sealed before external scoring. Simulator state was available only for independent scoring and post-lock diagnosis.
- **Keep Candidate B as development evidence of opportunity. Close the fixture search.** No additional M2 optimization, reviewer fit, policy update, confirmation or promotion follows this screen. A bounded independent optical check can address the release-versus-seat distinction without using these starts as labels. This known fixture cannot serve as an unseen RQ1 constraint.
- The next world-model study needs its own [Phase C registration](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md). Establish the policy-matched old placement evidence, rack-free pickup archive and separate choice training. Compare a direct predictor, action-aware retrieval, the original model, a no-reread control and the revised model on new parents. All must receive the same observations and motor authority. Log the selected offset and height before motion, execute that exact choice in the same run and retain every failure. An independent successor-swap intervention is needed to attribute benefit to imagined consequences. Actual skill routing needs competing motor skills, a separate test from choosing among grasp offsets. RQ3 and M5 remain open.
