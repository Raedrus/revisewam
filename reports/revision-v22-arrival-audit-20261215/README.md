# ReviseWAM 2.2 · Why the low +32 mm grasp never reached PLACE

**The wrist tracked a target that left the tab too far from the station.** In the 11 lower-grasp arrivals with a usable optical estimate, the median horizontal tracking error was 1.31 mm. The estimated tab center was still 12.74 mm from the station center. The same offset at 17 mm height reached PLACE on 16 of 18 starts. The estimate at lift already predicted much of this difference.

This is a post-hoc diagnosis of the [fresh three-policy development study](../revision-v22-completion-20261215/README.md). All 126 assignments were retained. No action, feedback rule, support radius, model or threshold changed. There are three independent reset parents. The diagnostic uses RGB and encoders only. The admission decision is an instrument reading, with no independent simulator pose or seating reference.

![CARRY correction range and arrival estimates](carry-range.png)

## Where the error came from

The [actual actor](../../training/revision_v22/motor.py) forms its horizontal wrist goal from a learned optical endpoint and a small two-axis correction. We recovered the target from the member state recorded in each CARRY command and verified matching endpoint context at CARRY entry and the last command. At the arrival observation we projected the wrist-relative optical center into the station frame using measured joints. In that frame the observed tab error is exactly the vector sum of two terms.

1. The wrist's measured position minus its commanded endpoint measures tracking error.
2. The commanded endpoint plus the observed hand-to-tab displacement minus the station center measures the error left by the target and realized hold together.

The second term uses a **later observation**. It is strictly diagnostic. It does not say that the tab would have stayed in the same position under a different action. The following medians summarize magnitudes separately and need not add.

| Offset and height | Reached PLACE | Measurable at arrival | Wrist tracking | Target and realized hold | Tab to station |
|---|---:|---:|---:|---:|---:|
| −12, 13 mm | 14/18 | 14 | 0.39 mm | 0.80 mm | 0.85 mm |
| 0, 13 mm | 18/18 | 18 | 1.01 mm | 1.19 mm | 0.79 mm |
| +12, 13 mm | 18/18 | 18 | 1.30 mm | 2.69 mm | 1.51 mm |
| +12, 17 mm | 18/18 | 18 | 0.98 mm | 1.62 mm | 1.66 mm |
| +22, 13 mm | 18/18 | 18 | 1.57 mm | 6.68 mm | 5.09 mm |
| +32, 13 mm | 0/18 | 11 | 1.31 mm | 14.03 mm | 12.74 mm |
| +32, 17 mm | 16/18 | 18 | 1.42 mm | 5.82 mm | 4.54 mm |

At +32 mm and 13 mm height the median requested wrist X relative to the station was +41.21 mm on those 11 measurable arrivals. The median tab offset relative to the wrist in world X was −27.13 mm. At the higher grasp the corresponding values were +32.31 and −26.69 mm. The requested endpoint changed much more than the observed hold. Of the 18 low-grasp assignments, two stopped outside learned support and one at the range guard. Four had unresolved optical estimates, seven were outside the admission region and four were uncertain at its boundary. We did not count an unavailable optical reading as a measured geometric miss.

## What the controller knew at lift

We replayed the [deployed predictor](../../training/revision_v22/identified.py) with only lift RGB and five joint samples and matched its recorded predictions. The earlier draft polynomial was superseded before this study. The model estimates initial X error and pitch, then proposes a correction inside the measured support of training interventions. The [signed response fit](../revision-v22-20261215/carry-fit.json) estimates about 0.935 mm of X response per mm of X request and −0.459 mm per degree of pitch request.

The correction set obeys $|u_x|/2 + |u_\theta|/4 \leq 1$, with units of mm and degrees. For that local linear map the largest possible change in X is $\max(2|0.935|,4|{-0.459}|)$, or **1.87 mm**. This is an optimistic model calculation. It ignores the additional total adjustment guard and does not establish a robot hardware limit.

On the 11 measurable lower-grasp arrivals the model predicted a median +14.62 mm error before correction, applied an estimated −1.85 mm correction and predicted +12.76 mm after it. The optical estimate at arrival was +12.68 mm in X, with a median absolute prediction error of 0.28 mm. These signed X values differ slightly from horizontal distance, which also includes Y.

The most permissive existing optical radius is 1.51 mm. Even ignoring Y and all other rejection reasons, the 10 mm rule therefore leaves at most 8.49 mm in X. We compared this allowance with the smallest absolute error predicted over the correction set, without looking up the later visibility class. The archived controller did not run this analysis online.

| Descriptive warning, among 120 executed carries | Later refusals flagged out of 18 | Admitted starts flagged out of 102 |
|---|---:|---:|
| Flag the known low +32 mm assignment | 15 | 0 |
| Predicted X before correction | 17 | 1 |
| Predicted X with requested correction | 17 | 0 |
| Smallest predicted X magnitude in local range | 17 | 0 |

Six assignments ended before CARRY. The two extra refusal warnings over the assignment-only comparison came from one parent at +32 mm and 17 mm height. The two model-based checks in the final rows agreed on every case. The remaining unflagged refusal was an unreliable optical reading. Neither alarm demonstrates improved behavior. The chart groups by assigned intent only for reporting.

## Implication for the WAM

The lift observation is too late to change a completed grasp. A useful world-model test needs to forecast the consequence **before pickup**, predict more than the command's average outcome and improve actual choice under identical action authority. A different question is whether an independently trained CARRY version can move the endpoint within qualified support. A wider clamp, a special rule for +32 mm, filtering these starts, or adjusting the reviewer would compromise the comparison. No controller promotion follows from this audit.

[All observed terms](observations.json) · [Lift-only forecast replay](authority-audit.json) · [Control counts](summary.json) · [Verification](verification.json)

Use the lab environment with the [original sensor histories](../../handoff/V2_2_COMPLETION.md) to verify.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B -m training.revision_v22.arrival_decomposition verify
"$py" -B -m training.revision_v22.arrival_authority verify
"$py" -B -m training.revision_v22.arrival_report verify
```
