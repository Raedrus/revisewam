# IO +32 mm partial-seat failure

**The third replay failed the seating criterion.** The model ranked +32 mm first, the robot executed it, and the jaws released the tab. After withdrawal and settling, the end near the yellow post stayed raised above the seat. The corrected replay calls this **FAIL · partial seat**. The original sealed IO +32 mm branch retains its separately reviewed seated outcome, and its terminal image shows a lower, flatter pose.

![Corrected clip showing the raised end after withdrawal](partial-seat-preview.jpg)

## What each chapter shows

The scores below are the original sealed RVQ v3 seed-0 weighted forecasts. Each replay uses the archived start configuration and command.

| Chapter | Sealed top choice | Executed command | Replay outcome |
| --- | --- | --- | --- |
| 1 · OI close | +12 mm, 0.887 | +12 mm, the selected command | Seated after withdrawal |
| 2 · OI close | +12 mm, 0.887 | +32 mm, deliberately replayed as an alternate, score 0.010 | Failed. The tab stayed in the jaws |
| 3 · IO close | +32 mm, 0.884 | +32 mm, the selected command | Failed. The tab was released and remained partially seated |

[Corrected 88-second video](decision-replay.mp4) · [Interactive viewer](index.html) · [Original sealed decisions](../breakaway-hold-repair-v3/prepickup/decisions.json)

## When the IO failure becomes visible

| Elapsed simulation time | Evidence |
| --- | --- |
| 12.90 s | Arrival recorded. The tab was still held above the fixture |
| 18.87 s | The wrist was at approximately 20.27 mm tool-tip Z, with a 23.07 mm finger gap. The jaws still held the tab |
| 18.93 s | The first sampled finger gap above 29 mm measured 36.74 mm. Opening had begun |
| 19.13 s | The oblique camera showed an underside gap as the jaws opened. The sampled finger gap was 78.84 mm |
| 23.73 s | The jaws had withdrawn and the 45 settling ticks had elapsed. The underside gap remained visible |

The elapsed times use the 30 Hz control clock. Camera and encoder samples are recorded every two ticks. The arrival image below is the sample immediately before the recorded arrival event. [Replay timeline and encoders](media/io-+32/timeline.json) · [Replay execution flags](media/io-+32/audit/outcomes.json)

![Arrival, closed jaws, opening, and settled outcome from the fixed fixture camera](seating-timeline.jpg)

## Likely failure point

The place routine authorizes jaw opening when tool-tip Z is at most 24 mm, lateral deflection is at most 4.5 mm, and the current finger gap is at least 16 mm. These are hand measurements. The release rule has no measurement of whether both ends of the tab are flush against the seat. Here the sampled minimum tool-tip Z was 20.17 mm and the tab still ended up perched. About six seconds elapsed from arrival to opening, consistent with the 180-tick descent budget being exhausted before release. The replay exposes a false acceptance at release. The camera angle and gripper occlusion leave the exact contact surface unresolved. [Place routine](../../training/rack_skills.py#L360) · [Original flush-seating rubric](../../plans/fixture-guide-reversal.md#L53)

The archived and replayed runs both recorded lift and arrival, with a zero starting joint delta against the captured start. The RGB-estimated arrival hold was +8.87 mm in the archive and +9.77 mm in the replay. Estimated tab depth relative to the tool tip was −10.00 mm in the archive and −11.05 mm in the replay. These sensor estimates identify a plausible change in the hand-to-tab geometry worth checking. The data leave open whether that shift caused the perch, or whether contact during insertion or release created it. [Replay comparison receipt](media/io-+32/provenance.json) · [Archived branch scores and arrival estimates](../breakaway-hold-repair-v3/results/prepickup.json)

![Side-by-side comparison of the new replay and the original archived terminal image](replay-vs-archive.png)

## Troubleshooting order

1. **Isolate the placement failure.** Keep the IO close start, +32 mm command, and model scores fixed. Run matched repetitions with the same executor under the original sparse capture and the continuous replay capture. Log the release predicate values, the descent-loop exit reason, and RGB and encoder samples at arrival, lowest pose, jaw opening, and withdrawal. Keep OI +12 mm as a matched example of a full seat.
2. **Check when the gap first appears.** Compare the two tab ends against the fixed fixture from the oblique and overhead RGB views. A gap while the jaws still hold the tab points toward insertion or approach geometry. A gap that first appears during opening or withdrawal points toward the release motion or contact during withdrawal. Mark occluded frames unreadable.
3. **Separate release from success.** Record release as an executor event and score terminal success only when settled RGB shows the tab lying flush within the guides and stops. Use repeated verified successes and failures to design a sensor-based check before changing the place routine or retraining V/Q.

The corrected failure applies to the new replay. The sealed choices, terminal images, and original 24-scene result files remain the experiment record. [Replay label correction](replay-review-v2.json) · [Original evaluation report](../breakaway-hold-repair-v3/results/REPORT.md)
