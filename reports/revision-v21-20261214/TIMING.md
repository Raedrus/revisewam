# Can the planner tell when to look?

The original actor's training runs let us ask two separate questions. Will the jaw open? Can the predictor place an expensive nine-tick rollout around that event? The answers differ.

The [retrospective check](timing-check.json) found 7/16 openings inside a nine-command window around the actual lowest tip position. A second window at the first 25 mm rise missed all eight subsequent reversals. These anchors used future readings solely to measure coverage. They cannot schedule a live plan.

In a second [exploratory probe](../../plans/revision-v21-clock.json), each held-out reset lost **all** of its intents from the reference set. The query at PLACE entry contained the five most recent joint readings, previous target and latest available wrist and fixture images. For the later query we waited for actual confirmed opening. Its prediction would only be available then. We computed the event fraction and earliest most populated nine-tick interval among the references. Unknown continuation was censored.

| Reference set | Opening Brier ↓ | Openings covered | Reversal Brier ↓ | Reversals covered |
| --- | ---: | ---: | ---: | ---: |
| All other training groups | 0.2528 | 0/16 | 0.2735 | 0/8 |
| Three nearest by joint data | 0.1971 | 4/16 | 0.2444 | 3/8 |
| Three nearest by joint data and RGB | 0.1039 | 4/16 | 0.3111 | 2/8 |

Opening Brier improved over the unconditional reference on all eight training groups. It used 31 PLACE entries from 32 assignments. The reversal comparison had 15 known continuations and one censored continuation. The RGB model allocated 21 windows at entry, including five for runs without an opening. It allocated 13 windows after confirmed opening, including seven for runs without a reversal. The number of events covered includes all observed events, even when no window was assigned.

The data support testing an endpoint forecast first. They give little reason to trust a single narrow predicted interval. This is an exploratory, within-training comparison on the original actor. The labels were already inspected in aggregate. No validation or confirmation episodes entered it. A replacement actor needs its own timing fit and matched direct-predictor comparison before explicit local imagination earns credit.

[Exact per-query records](clock-probe.json) · [Implementation](../../training/revision_v21/clock_probe.py)
