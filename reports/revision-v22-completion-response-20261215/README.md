# ReviseWAM 2.2 · Can the learned arm wait for the fingers?

**Yes, on this bounded intervention.** Feedback training changed the arm's behavior during real simulated execution. In a fresh 1.2 s command delay, the feedback-trained policy passed 11/12 attempts versus 0/12 for the policy with the same learned finish readout and the original motion weights. Both passed 12/12 with normal timing. This establishes a narrow motor response. The [ordinary placement comparison](../revision-v22-completion-20261215/README.md) still failed its gate.

[Watch the 48 trials](opening-response.mp4) · [Trial table](responses.csv) · [Registered method](../../plans/revision-v22-completion-response.json) · [Independent checks](verification.json)

## Reading the film

Each chapter shows four independently executed starts aligned to the first eligible opening proposal. The left column uses normal execution and the right delays the opening command for 36 control intervals. The top row uses the learned finish readout alone. The bottom row adds the feedback refit. Both receive their own previous **applied** targets, encoder measurements and RGB history. The video begins each chapter one second before the proposal. The actor continues to decide how to move, whether to request opening and when to finish. There is no teacher and no automatic opening after the delay.

Look at the two right-hand views early in the [first chapter](opening-response.mp4). The feedback policy keeps requesting opening while its fingertip height stays close to the starting value. The other arm starts withdrawing with closed fingers, then stops requesting opening. The [last chapter](opening-response.mp4) starts at 2:09. Both delayed arms lose the required gap. In the feedback execution the fingers close to about 4 mm and the tip moves down 4.17 mm over the common window. It later withdraws, but the response still fails. All failures are included.

## Independent response study

The [protocol](protocol.json) was bound before the earlier normal study's RGB results were revealed. The diagnostic ran only after both new policies produced at least 24 measured openings and passed the WAM command compatibility check. Three fresh reset parents were crossed with IO and OI, +12 mm at 13 and 17 mm height, two policies and two timing conditions. Each cell has 12 attempts from **three independent parents**.

An isolated harness changed the accepted finger target to 2 mm per finger starting at the policy's own first continuing full opening proposal. After 36 issued commands it stopped intervening. The policy received the joint readings and previous accepted target as usual. No change was permitted to the arm, veto, event logits, measured state, GRU or control clock. This tests a command being withheld. A physical actuator failure could present different observations.

| Policy and timing | First measured opening | Rise ≥2 mm before opening | Valid finish | Clear withdrawal | Complete response |
|---|---:|---:|---:|---:|---:|
| Finish only · normal | 12 | 0 | 12 | 12 | 12/12 |
| Feedback · normal | 12 | 0 | 12 | 12 | 12/12 |
| Finish only · delay | 12 | 12 | 0 | 0 | 0/12 |
| Feedback · delay | 12 | 0 | 12 | 12 | **11/12** |

A complete response requires a supported measured hold at the trigger, full delivery of the assigned condition, at least 16 mm measured gap before opening, less than 2 mm rise, a new accepted request followed by encoder confirmation, no dip, a learned finish at or above 90 mm and clearance after 45 settlement ticks. The normal and delayed conditions earned no seating credit. All 12 delayed finish-only attempts eventually opened but reached the 370-command PLACE timeout. The delayed feedback policy issued an accepted full opening request at the first available tick in every case. Opening was measured two ticks later in 11 cases and three ticks later in one case.

The [prespecified comparison](result.json) required at least eight delayed responses spanning all parents, racks and heights, a gain of at least three, and no normal-response decrease. It passed with 11 paired gains and no losses under delay. One sibling pair failed in both arms. The same two policies had met the finish criterion on all 88 completed instructor-controlled training histories. Their live delayed trajectories therefore demonstrate why a successful offline finish prediction alone is insufficient.

## Comparing an equal interval

The primary rise measurement runs until the first measured opening. Since this occurs much later for finish only, we also measured the same 36-command period in both arms as a [post-hoc check](common-window.json).

| Median across delayed starts | Finish only | Feedback |
|---|---:|---:|
| Maximum upward excursion during the common interval | 19.32 mm | 0.10 mm |
| Number of full-gap requests during the 36 intervals | 6.5 | 36 |
| Time from trigger to measured opening | 214 ticks | 38 ticks |
| Maximum rise through the last observation before opening | 44.68 mm | 0.10 mm |

The 36-tick delay was also used in training. The new evidence concerns transfer to fresh resets and unassisted **arm** motion under that known command disturbance. Generalization to unseen delays, action selection, robust grasp retention and autonomous repair remain open. The two policies share the same learned finish readout, while feedback changes motion and event parameters together. This study does not isolate a particular sensor modality. No simulator scores, placement labels or hidden setup variables entered the policy. No evaluator was asked to grade seating. All 48 starts remain permanently excluded from training.

## Verification

The shuffled replay reproduced all 30,026 learned calls, including 13,057 PLACE proposals. Of the 31,646 recorded writes, 1,620 were final target holds. The 864 delayed intervals were all accounted for. For each original proposal, the audit checked every unchanged arm component, the event and veto, the scheduled jaw substitution, the actual applied command, the full readback and the subsequent observation. No start was repeated. The H.264 video decoded through all 4,237 frames. The 48 new diagnostic starts bring the signed motor chain to 1,128 and cumulative accounting to 2,281. These cumulative charges include earlier development and training work.

Run these read-only checks with the [prior archives](../../handoff/V2_2_COMPLETION.md), the signed `completion-response` allocation and source manifest, the `outputs/revision-v22-20261215/completion-response/` recordings and the public receipts in this folder.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B handoff/check_v22_response.py
"$py" -B handoff/check_v22_response.py --full
"$py" -B -m training.revision_v22.response_window verify
"$py" -B -m training.revision_v22.run tests
```

For the upstream failure analysis, see [the CARRY range audit](../revision-v22-arrival-audit-20261215/README.md). A good response to delayed fingers cannot recover an attempt that never reaches PLACE. No policy was promoted and M2 remains open.
