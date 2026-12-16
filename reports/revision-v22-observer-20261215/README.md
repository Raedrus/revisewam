# ReviseWAM 2.2 · Predicting when to open from recent motion

**Can the robot tell when to release before it sees an opening command?** On 44 instructor openings, an eight-reading history reproduced the exact opening tick 27 times. The same network given only the latest reading got zero. History also caused false requests on all three trajectories that stayed closed. This is an offline test of what the observations contain. No observer weights are connected to the motor, the WAM or the reviewer.

[Earlier motor and response study](../revision-v22-stability-20261215/README.md) · [Paired test video](../revision-v22-stability-20261215/withdrawal-feedback.mp4) · [Architecture](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md) · [Verifier](../../handoff/check_v22_observer.py)

## Information and timing

The [input records](../revision-v22-stability-20261215/settling-replay.json) come from a signed motor **training** cohort. The learned arm moves. An independent sensor-only instructor controls the jaw. Forty-seven of 56 trials reached PLACE, nine stopped upstream. All nine are retained without a fictitious teaching target. Forty-four trajectories ended the decision interval with an opening request. In the other three the instructor never requested opening.

At every control tick, the observer receives four quantities derived from measured arm motion and the learned camera-based pose reference. They are horizontal distance to the reference, absolute height error, rotation discrepancy and the latest fingertip displacement. A 32-unit input projection and a 40-unit GRU predict the probability of first opening conditional on having reached this tick without an opening. We optimize the probability of the actual first event, including survival until that event. For a censored trajectory only the observed waiting interval contributes. A request is the first probability of at least 0.5. No observed outcome of that command is an input. The control repeats the current feature eight times in the same network. A real history contains eight readings, each with its most recent displacement.

The [registered comparison](../../plans/revision-v22-release-observer.json) holds out each entire reset group with every sibling command. Each fold uses three fixed seeds and exactly 1,000 optimizer steps. There is no clock, previous command, finger gap, sequence duration, teacher rule, setup identifier, arm decision or simulation label on the feature path. The histories are cut at the first instructor request. The observer cannot earn credit by copying an open jaw.

| Reference and inputs | Early / 44 | Exact / 44 | Had not requested by onset / 44 | False requests / 3 | Mean negative log likelihood |
|---|---:|---:|---:|---:|---:|
| Measured pose, current | 2 | 0 | 42 | 2 | 3.272 |
| Measured pose, history | 5 | 27 | 12 | 3 | 1.599 |
| Commanded height, current | 4 | 0 | 40 | 0 | 2.859 |
| Commanded height, history | 7 | 27 | 10 | 2 | 1.374 |

The [original histories](result.json) did better on exact timing in every held-out group. The three non-openings all belonged to one group. When that group was held out, there were **no complete negative learner trajectories in training**. Both history variants exceeded the registered limit of one false request. Changing the threshold after seeing these cases would obscure that failure.

## A measurable error in the reference

The earlier reference regression used the observed arm pose just before the instructor's opening command. On a moving arm, that pose can differ from the instructor's commanded destination. In the three non-opening cases, the reference was 0.55–0.75 mm above the instructor's target height. This estimate is a diagnostic on already seen practice.

We [changed one regression target](../../plans/revision-v22-command-reference.json) on the signed demonstrations. Forward kinematics of the actual commanded joints supplied height. All other outputs kept their original coefficients. On 48 teaching demonstrations held out by parent, the 90th percentile absolute error against the commanded height fell from **0.443 to 0.023 mm**. This measures agreement with a demonstrated command. It says nothing about actual seating clearance. The [retrained observers](command-result.json) kept the same inputs, seeds and optimization budget. The improved reference reduced false triggers from three to two and left exact timing at 27/44. The actor still uses its prior reference.

### Separate earlier trajectories

Two earlier unassisted practice rounds covered 98 assigned starts and seven independent reset groups. Eighty-two entered PLACE. We reconstructed what the instructor would have requested on each observed prefix. Each comparison stopped at the earlier of the first independent teacher request and the learner's own first request. In 38 there was an observed instructor onset. In 44 the learner intervened before the instructor asked to open. Those 44 are **right-censored**. Their observed intervals can reveal an early trigger. They cannot demonstrate that a policy would stay closed indefinitely.

| History reference | Exact / 38 | Early / 38 | No prediction by onset / 38 | Triggers on 44 censored prefixes | Mean negative log likelihood |
|---|---:|---:|---:|---:|---:|
| Measured | 29 | 2 | 7 | 0 | 0.320 |
| Commanded height | 29 | 0 | 9 | 1 | 0.291 |

The 82 prefixes supplied no gradients. The old cohorts had already been explored during actor development, so the comparison cannot substitute for fresh qualification. The new response-test trials and previous placement evaluations remain outside both fit and transfer.

## Independent demonstrations of incomplete approaches

The [additional demonstration plan](../../plans/revision-v22-approach-practice.json) assigns four new reset parents to both familiar racks, the two +12 mm grasp heights and three vertical approaches. Frozen learned GRASP and CARRY run first. A dedicated teaching arm approaches with a 0, 1 or 2 mm increase in its height target. The jaw instructor receives the unaltered optical observation and measured joints. Only the teaching arm knows the variation. A demonstration ends after one opening request or a 150-tick PLACE horizon. A short approach can remain closed. The model sees no assignments and learns from actual measured motion. These controlled examples have a different distribution from complete learner executions.

The [matched observer study](../../plans/revision-v22-negative-support.json) compares the complete demonstration set with a history control trained on demonstrations that reached an opening, and a current-only control. Every arm shares the same learner-state prefixes in its training folds. One reset group from each source is held out at a time. All models use identical budgets. The goal is to test whether additional examples of staying closed improve the judgment in new groups. The comparison cannot authorize live commands, withdrawal or promotion.

### What changed on the learned arm

All 48 assigned starts were verified. The [signed cohort](../revision-v22-release-20261215/approach-practice-sources.json) has 17,111 upstream learned calls and 5,834 teaching commands. All 22,945 writes were reconstructed. The [replay](approach-replay.json) found 32 requests and 16 trajectories that remained closed through the full 150-tick teaching interval. Both classes covered all four groups and both arrangements. All 0 and 1 mm variants opened. All 2 mm variants stayed closed. The class is therefore confounded with the approach variation, even though that variation is absent from the features.

| Observer | Exact on scripted arm / 32 | False triggers on scripted arm / 16 | Exact on learned arm / 44 | False triggers on learned arm / 3 | Exact on earlier observed requests / 38 |
|---|---:|---:|---:|---:|---:|
| Current reading and all demonstrations | 30 | 0 | 2 | 2 | 1 |
| History and only opening demonstrations | 29 | 11 | 21 | 2 | 22 |
| History and all demonstrations | 27 | 0 | 18 | 3 | 22 |

**The [matched comparison](support-result.json) failed transfer.** Adding the controlled negatives eliminated false triggers on the scripted arm but left all three on the learned arm. It also reduced learned-arm exact timing from 21 to 18 cases relative to the matched opening-only arm. Both augmented history fits fell short of the earlier 29/38 exact predictions. These are predictions on recorded motion. No learned actor command was replaced by an observer decision.

![Measured approach motion on teaching and learner trajectories](motion-distributions.png)

The [post-hoc comparison](motion-distributions.json) uses the same feature hashes as the study. At the first instructor request the median fingertip travel was 0.110 mm per tick on the learned arm and 0.069 mm on the teaching arm. On non-opening trajectories the closest approach to the learned height reference was 1.003–1.486 mm for the learned arm and 1.686–1.709 mm for the demonstrator. The latter examples missed the region where the learned arm briefly approached the goal, then backed away. This is one plausible reason transfer failed. Three traces from a single group cannot establish a population effect.

## Consequence for the build

The 48 additional starts bring the running 2.2 record to 1,735 simulated starts, including demonstrations and interventions. The most recent physical task comparison remains the [negative retention verdict](../revision-v22-release-20261215/QUALIFICATION.md). The learned arm is capable of opening and withdrawing, and its sensor history contains predictive information about the instructor's criterion. None of the tested replacements is eligible for deployment. No scoring-only facts entered training, no observer adjusted the actor, and no evaluation example entered the fit. M2 remains open. The program has no live RQ2 routing or RQ3 revision evidence from these tests.

The observer study is closed. Preserve the original folds and all 84 fitted observer checkpoints. A meaningful next experiment would need independent learner-generated near misses across multiple reset groups, with complete observations before opening. Additional scripted height variations cannot by themselves establish transfer. Keep the arm, command reference and each score frozen when testing that data dependency.

### Reproduction

From the project root, with the lab Python environment and the original source tree, run the following read-only checks.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B handoff/check_v22_stability.py
"$py" -B handoff/check_v22_observer.py
"$py" -B handoff/check_v22_observer.py --full
```

The default verifier checks signed public records, parent separation, event cutoffs and the numerical decisions. The full mode also needs CUDA and the local archives described in the [previous guide](../../handoff/V2_2_STABILITY.md). Under `outputs/revision-v22-20261215/` restore `preopen-observer/`, `command-reference/`, `approach-practice/` and `negative-support/`. Full mode replays the per-frame teacher labels, actuator records and all saved observer predictions. It does not fit models or lease simulation trials. The [manifest](verification.json) identifies the exact sources, reports and test code.
