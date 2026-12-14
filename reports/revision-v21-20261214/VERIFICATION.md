# ReviseWAM 2.1 evidence check

## What the milestone records support

| Requirement from the [official design](../../REVISEWAM_2_1_ARCHITECTURE_DESIGN.md#123-milestones-and-scope-of-automation) | Evidence and decision |
|---|---|
| M1 instrumentation | **Passed for development.** [Instrumentation receipt](M1.json) covers the 31 complete roll-ins, 1,086 exact replays, 5,832 native pairs and 4,825 eligible correction states. The interrupted GRASP prefix contributed zero correction states and remains a charged failure. The original parent and design checks remain intact. |
| M2 learned behavior | **Partial.** [Teacher-free motor and individual controls](CONTROLS.md) and [nominal qualification](QUALIFICATION.md) passed their development checks. The primary [handoff](HANDOFF.md) and [live feedback](REVIEW.md) checks failed. The [foreground retest](FOREGROUND.md) lacks natural invalid free arrivals. The [matched reviewer](INSPECTOR_RESULTS.md) was tested on a controlled height distribution. Neither secondary result closes all original gates. The [later visual check](CLEAN_FEEDBACK.md) passed ordinary cases but abstained on 57/64 near-threshold cases. [Pre-opening calibration](OPENING.md) lost a protected win. The [live handoff intervention](HANDOFF_LIVE.md) gained six seats on balance but missed cross-rack replication. There is no single qualified motor and feedback bundle. |
| M3 world action model | **Open.** [Perturbations](MOTION.md) test one-step prediction. [Offline sensor replay](SKILLS.md) starts at supplied decision times. A policy-matched archive, validated longer rollouts and live execution at genuinely competing skill choices remain outstanding. |
| M4 autonomous revision | **Open.** [Tests of transactions and forks](METHOD.md) establish software behavior. No blind stream selected a repair, elected to retain a model and verified both kinds of decision on new draws. |
| M5 confirmation | **Sealed.** All allocations are for development. No confirmation draws, scores or promotions are authorized. |

The later [feedback instruction](TRAINING_BOUNDARY.md) controls how these results may be used. Initial inspector-supervised reviewers are frozen experimental instruments. No measured outcome, privileged metadata, prediction from those reviewers or post-hoc analysis can become a training adjustment in this run.

## Reproduction checks

The [handoff](../../handoff/V2_1.md) gives the read-only commands. The legacy validator verified 979 attempts across 113 reset groups. Its historical diagnostic verified 52 policy replays, 794 records and 506 settled pairs. The combined 2.0 and 2.1 suites passed 203 tests at the six-hour checkpoint and 214 with the extension using importlib mode. These include malformed camera payloads, a changed outcome label that must leave the motor fit identical, unsupported corrections, incomplete paired evidence and accidental reset reuse.

The portable validators test source bindings, cohort identities, camera decisions, event arithmetic, fits and recorded measurements. The local checks also rehash raw inputs. Each movie replay uses the recorded policy inputs, so it can establish which motor supplied a command. Replay alone cannot establish that the policy chose a useful time to act. The application assumes a trusted host. A checksum detects a change relative to a saved record. It does not independently certify what the host did.

The workstation experienced memory pressure earlier in the run. The kernel closed ChatGPT and Feishu. Later simulator launches run serially with per-process memory limits. The [run record](README.md#integrity-and-incident-record) preserves the interruptions and resume rules. No interrupted start was retried.

### Original six-hour allocation

The [capture inventory](capture-inventory.json) links 1,766 unique starts to 404 reset groups. Of those starts, 1,765 have completed seals and one has the separate charged interruption record. These include sensor captures, handoff-only studies, controls and partial trajectories. They are not 1,766 task attempts. Additional experiments after the extension use separate schedules and directories.

The inventory compared hashes of the two settled PNGs on 240 dedicated reviewer training packets against the corresponding 750 assessment packets with both images present. The analogous CARRY check compared lift and arrival wrist PNGs on 24 practices against 96 assessment pairs. Neither check found a shared image pair or even a single corresponding image with identical bytes across the split. These checks complement the separate reset and role checks. They cannot rule out visually similar scenes or an unrecorded source of leakage.

### Combined accounting after the separately registered continuation

The [extension checker](../../handoff/check_extension21.py) verified 24 new practices, 72 three-way motor executions, 48 staged RGB challenges, 64 visual precision challenges, 64 live review attempts, 24 timing diagnostics and 64 handoff comparisons. The 360 starts used 154 additional independent reset groups. The combined ledgers contain 2,126 starts, 2,125 complete seals, one charged incomplete start, 558 groups and zero confirmation starts. All 1,096 registered source references checked locally. Repeated references can refer to one file.

The local check found no identical wrist exposures between opening practice and the other extension roles. The additional 292 settled camera pairs had no corresponding image identical to a dedicated reviewer training frame. Both follow-up films have exact recorded-input command replays. The example images are checked against the original slot seals. The [readback restart](gate-readback-incident.json) retained every assignment and all predictions. It had no authority to repeat an attempt.

### Stop decision

The [development exits](../../REVISEWAM_2_1_ARCHITECTURE_DESIGN.md#112-proposed-development-exits) rule out repeatedly sampling a panel to obtain a pass. The revised CARRY candidate failed retention. Natural invalid free arrivals are still missing. On the last calibrated supported starts every arrival was in range. A single centered action exhausted the available successes on the original paired menu. None of these results supports promoting the candidate, fitting the next stage on these evaluation examples or opening M5. The [live report](HANDOFF_LIVE.md#decision) specifies a prospective test of the missing evidence.
