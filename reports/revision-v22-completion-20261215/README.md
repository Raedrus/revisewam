# ReviseWAM 2.2 · Does the new finish decision improve placement?

**The new controller fixed when the arm reports completion. It did not improve the seat count on this panel.** It earned 30/42 confirmed sensor wins, compared with 33/42 for the unchanged optical P1. It also missed the arrival requirement on OI. Both failures block promotion. M2 remains open.

[Watch all six preselected triplets](learned-place.mp4) · [All 126 starts](starts.csv) · [All changed outcomes](discordant.csv) · [How to verify](../../handoff/V2_2_COMPLETION.md)

## What actually ran

Three trained policies made independent attempts on the same 42 assignments. The host assigned the grasp target and the order GRASP, CARRY, PLACE for this motor comparison. Learned policies generated the joint and finger commands throughout. No instructor, retry, forced release, or simulator verdict was used. We froze the original GRASP, two-axis CARRY, optical admission test, bounds and RGB reviewer. There were three independent reset parents, each crossed with both racks and seven intents on all three versions.

- **Original** used the optical P1 development parent. This is distinct from the earlier 2.1 actor used for protected retention.
- **Finish only** kept those motor weights and learned a separate finish decision from current tip height, vertical velocity, finger positions and the previous finger targets. It kept the original learned abort margin.
- **Feedback** used the same finish readout and also learned from practice with prompt and delayed opening. Each P1 member retained its own recurrent memory. The last trunk layer and motion and event heads were updated from the optical parent. No rejected checkpoint was used.

The [training protocol](../../plans/revision-v22-completion-fit.json) retained each movement while masking 256 unsupported finish targets found in the [old demonstrations](../revision-v22-finish-20261215/README.md). The 112 earlier practice assignments were used only in their training role. On 88 completed practice histories, both new versions predicted a valid finish on all 88. For the 42 delayed cases, the feedback version reduced mean per-parent vertical command error while waiting from 1.478 to 0.081 mm. Neither version predicted the instructor's exact abort tick on any of the six aborted histories. These are in-sample observations. The measurements below use **fresh** starts.

## Fresh execution

| Policy | Rack | Assigned | Lifted | Admitted | Open and clear | Known RGB after clearance | Confirmed wins | Abort or fault |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | IO | 21 | 21 | 18 | 18 | 17 | 16 | 2 |
| Original | OI | 21 | 21 | 17 | 17 | 17 | 17 | 2 |
| Finish only | IO | 21 | 20 | 16 | 16 | 16 | 14 | 0 |
| Finish only | OI | 21 | 21 | 18 | 18 | 18 | 15 | 1 |
| Feedback | IO | 21 | 21 | 18 | 18 | 18 | 16 | 1 |
| Feedback | OI | 21 | 21 | 15 | 15 | 15 | 14 | 4 |

All 102 admitted placements opened and withdrew clear with no measured reclosure. The original's first finish decision met the 90 mm height floor in 30/35. Finish only met it in 34/34 and feedback in 33/33. All five low original finishes occurred at −12 mm. Their first finish heights ranged from 88.32 to 89.27 mm and their settled heights ranged from 90.78 to 91.89 mm. All five were already credited as sensor wins. The earlier timing error therefore offered no lost seats to recover in this sample.

We applied [the registered decision](../../plans/revision-v22-completion-live.json) unchanged. Feedback admitted 15/21 lifted starts on OI, below the 75% floor. The second failed criterion was 30 wins against the required 33. Finish only was a comparison arm and cannot substitute for the registered candidate. No confirmation or protected qualification cohort was opened.

| Intent in mm, offset and height | Original wins | Finish-only wins | Feedback wins |
|---|---:|---:|---:|
| −12, 13 | 5/6 | 5/6 | 4/6 |
| 0, 13 | 6/6 | 5/6 | 6/6 |
| +12, 13 | 6/6 | 6/6 | 4/6 |
| +12, 17 | 6/6 | 4/6 | 6/6 |
| +22, 13 | 5/6 | 5/6 | 5/6 |
| +32, 13 | 0/6 | 0/6 | 0/6 |
| +32, 17 | 5/6 | 4/6 | 5/6 |

**Where the losses occurred.** Feedback kept 29 of the 33 original wins, gained one and lost four. Two losses were upstream, one unresolved lift and one admission sensor fault. Both other losses were on +12 mm at 13 mm height on the same reset parent, once on each rack. All three policies reached PLACE on 31 matched assignments, with 29, 26 and 28 wins respectively. At +32 mm and 13 mm height, none of the 18 trials reached PLACE. The differences before PLACE cannot be attributed to its decoder. Independent sibling executions can reach slightly different sensor states. Three parents are insufficient for a reliable population ranking.

**What to watch.** In [the movie](learned-place.mp4) the left column shows original P1, the middle shows finish only and the right shows feedback. The chapters starting at 0:26 and 1:42 show the two +12 mm losses. In both the gripper opens, the tip clears and the tab remains visibly misaligned in the feedback arm. The first chapter also retains an early lift failure. The 30 Hz playback marks repeated 10 Hz RGB frames, aligns each column at PLACE entry and holds the final camera views. The visual verdict comes only from the independent frozen RGB reviewer. No physical seat score was collected. The [chapter record](learned-place.json) binds every clip to the signed sources.

## What the WAM can reproduce

The ordinary motor audit independently reproduced all 67,814 policy calls, plus 4,590 settlement holds, for 72,404 applied targets. It checked all 7,723 finish-only PLACE commands against the unchanged motor decoder at the same states. All motion chunks and veto decisions agreed. Differences in seating between independent starts cannot be read as identical-state arm changes.

The [registered bank replay](../../plans/revision-v22-completion-bank.json) then ran the actual learned GRASP, CARRY and corrected PLACE components inside a single-attempt WAM actor bank. It used private state for previews and replayed all 84 starts of the two new versions, including failures. The private preview and invocation agreed exactly. The invocation reproduced all 22,688 finish-only and 22,511 feedback calls. The separate analytical rollout calculation had a maximum arm difference of 0.000000239 radians or less, zero finger error and zero event or veto disagreements. This checks how the WAM evaluates the same action on an observed state. No live router chose the skill or intent here. A matched command is insufficient evidence for the accuracy or value of a learned future state.

[Training check](fit-result.json) · [Isolated worker parity](port-result.json) · [Blind RGB lock](validation-blind.json) · [Live audit](validation-result.json) · [WAM replay](bank-result.json) · [Post-hoc observations and timings](release-diagnosis.json)

Each optical PLACE member had 86,068 parameters. The feedback update trained 27,864 per member. The common finish module stores 456 scalars including the fitted normalization. These counts omit GRASP, CARRY, DINOv2 and other system components. Median PLACE actor calls were 2.43, 2.56 and 2.57 ms respectively. These are process call timings, excluding simulation, handoff, scoring and planning.

## Reproducibility notes

The first offline parity check exposed a different memory layout in the replayed inverse Jacobian. We restored the native layout in the reference only, retaining exact equality, the original worker and [failure record](first-parity-failure.log). The initial video reader pointed to an earlier archive. It failed before emitting a frame. The [corrected reader](film-reader.json) preserved all original trial IDs and rendering settings. The resulting 4,517-frame H.264 video decoded completely. A read-only WAM replay process ended with exit 143 before publication. The full check subsequently completed on the same signed inputs. No live start was repeated.

The signed motor ledger includes 954 prior starts and 126 new starts. Across the broader project, the earlier 2,107 assignments and these 126 give 2,233. The counts include development and training work. The three reset parents determine the independent sample size here. All 446 regression tests passed. The [verification receipt](verification.json) binds the full and portable results.
