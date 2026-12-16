# Why M2 stayed open

**The supported-family actor cleared every individual motor threshold. It failed the separate requirement to preserve every earlier win.** Later work pursued individual failure mechanisms without a clear rule for deciding when to stop. Much of the resulting evidence cannot resolve the promotion decision.

[Official requirements](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#qualification) · [Frozen qualification plan](../../plans/revision-v22-placement-qualification.json) · [Reconstructed decision](decision.json) · [Read-only checker](../../handoff/check_v22_m2_exit.py)

## Which evidence controls the decision?

The [registered qualification](../revision-v22-release-20261215/QUALIFICATION.md) tested original and refitted PLACE on independent first attempts under the same assigned targets. Both versions used the same learned GRASP and CARRY, limits, optical handoff test and RGB reviewer. Each version had six independent reset parents crossed with seven intents and two racks. The [implementation](../../training/revision_v22/release_qualify.py#L290) requires each rack to pass every individual floor, lose zero previously credited sensor wins and have no unmatched comparison.

| Registered result | IO | OI |
|---|---:|---:|
| Individual requirements passed by the refit | 18/18 | 18/18 |
| Compatible pairs | 42/42 | 42/42 |
| Original sensor wins | 7/42 | 9/42 |
| Refit sensor wins | 28/42 | 28/42 |
| Original wins preserved by refit | 7/7 | 7/9 |

Both lost credits were at 13 mm height on OI. The old policy succeeded at 0 mm offset where the candidate failed, and at −12 mm where the candidate was uncertain. The post-lock [independent scoring](../revision-v22-release-20261215/place-qualification-external.json) found 58/84 physical seats versus 16/84 for the original. It confirmed the 0 mm regression. The uncertain case physically seated. Neither fact changes the reviewer or the frozen sensor decision. [Watch both cases](../revision-v22-release-20261215/gain-and-retention.mp4).

The retention comparison measures whole executions. Initial resets were compatible but the tab could arrive in different holds. The [matched-hold diagnostic](../revision-v22-release-20261215/ISOLATION.md) found only 12 of 24 new pairs met the arrival tolerances. We cannot attribute the regression exclusively to the PLACE weights. The strict result still stands.

The supported pickup passed the [optical handoff screen](../revision-v22-20261215/README.md#handoff-result-on-592-fresh-starts). Free pickup lacked natural negative examples. Keep it outside the supported-family claim. The [clean reviewer](../revision-v21-20261214/CLEAN_FEEDBACK.md) has useful broad evidence but abstained on 57/64 fine-height challenges. No task that relies on resolving those tiny differences can inherit reviewer qualification.

## Where the loop came from

A series of sensible motor questions accumulated into an open-ended development program. Examples include diagnosing whether a controller can wait when the jaw fails to open, whether the arm can alter pitch, and whether a predicted arrival can be corrected. These questions matter for individual mechanisms. Each has a different endpoint from demonstrating that previously successful task starts still succeed.

- [Delayed jaw intervention](../revision-v22-completion-response-20261215/README.md) improved from 0/12 to 11/12. [Ordinary starts](../revision-v22-completion-20261215/README.md) produced 30/42 confirmed seats versus 33/42 for the development parent. The new actor did not earn a qualification attempt.
- [Joint CARRY practice](../revision-v22-carry-range-20261215/README.md) reached 4/6 handoffs on a difficult low +32 mm target, compared with 0/6 for three controls. The [fresh CARRY study](../revision-v22-carry-choice-20261215/README.md) compares independent motor responses to model-selected goal changes on +32 mm starts. Both studies end before PLACE. They cannot recover the 0 mm or −12 mm lost wins.

The [ledger](decision.json) distinguishes 874 signed starts between the last formal qualification and the latest 144-start comparison. After adding that comparison there are 1,018 subsequent starts, comprising 496 motor practice starts, 48 demonstrations, 354 development checks and 120 interventions. Zero of these were new formal motor qualification starts. The 17-cycle motor ledger totals 1,368. The broader historical count adds [1,041 earlier starts](../revision-v22-20261215/README.md#decision-and-cost) and [112 exploratory starts outside the signed motor ledger](../revision-v22-release-20261215/QUALIFICATION.md#integrity-and-cost). These 2,521 charges include training and diagnostic playback. They are neither independent task trials nor 2,521 policy-selected grasps.

## What would move the research forward?

1. Keep the qualification outcome, original deployment candidate and best development actor distinct. Stop optimizing individual offsets as an end in itself. Every offered action stays in the required panel. A perfect success rate on each action is absent from the exit criteria.
2. Under the existing architecture, a new eligibility attempt needs a genuinely changed candidate with independent development evidence addressing the retention problem. No repeat of the failed panel, exclusion of difficult intents, or relabeling of uncertain outcomes can pass the gate. A changed CARRY also changes the arrival distribution and needs requalification.
3. For the science, the most important next question is where a decision has value. The fixed +12 mm, 17 mm grasp received 12/12 sensor wins in this small qualification cohort. That leaves no observed room for a selector to improve on this particular sample. These observations do not establish that one grasp always works. [Section 9.4](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md#94-establish-that-a-meaningful-choice-exists) requires independent development starts, repeated rescues in opposite directions, and headroom over the best fixed action. No qualifying evidence for that comparison follows from one difficult grasp.
4. A separate exploratory track could freeze the unpromoted development library and test whether different observable conditions actually favor different decisions. This would require an explicit change to the current phase order. The present audit leaves the architecture, M2 verdict and M3–M5 permissions unchanged. No new motor study is triggered by the audit.
