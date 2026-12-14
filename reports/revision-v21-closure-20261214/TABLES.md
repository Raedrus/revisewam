# Handoff and switch evidence by condition

[Schedule](A2-assignments.json) · [Frozen calls](A2-predictions.json) · [Independent optical decisions](A2-decision.json) · [First commands](B2-command-replay.json) · [Enrollment](A3-scope.json) · [Diagnostics](feasibility.json)

## All assigned starts

| Pickup | X, Z in mm | Starts | Lifted | Reached | H2 yes | H2 no | H2 unknown | Reference valid | Reference invalid | Reference unknown |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Free | -12, 13 | 8 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| Free | 0, 13 | 8 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| Free | 12, 13 | 8 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| Free | 12, 17 | 8 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| Free | 22, 13 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 8 |
| Free | 32, 13 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 8 |
| Free | 32, 17 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 | 8 |
| Supported | -12, 13 | 8 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| Supported | 0, 13 | 8 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| Supported | 12, 13 | 8 | 8 | 8 | 8 | 0 | 0 | 8 | 0 | 0 |
| Supported | 12, 17 | 8 | 8 | 3 | 3 | 0 | 0 | 3 | 0 | 0 |
| Supported | 22, 13 | 8 | 8 | 6 | 6 | 0 | 0 | 6 | 0 | 0 |
| Supported | 32, 13 | 8 | 8 | 1 | 0 | 0 | 1 | 0 | 1 | 0 |
| Supported | 32, 17 | 8 | 8 | 1 | 1 | 0 | 0 | 1 | 0 | 0 |

Only reached handoffs receive an H2 and an optical call. A refusal before CARRY remains charged. Each row uses four independent reset groups on two racks. Rows share those same groups.

## Sensor comparisons at the normal end of CARRY

| Pickup | Rack | Check | Admitted valid / valid | Admitted invalid / invalid | Admitted unknown / unknown |
|---|---|---|---:|---:|---:|
| Free | IO | Legacy | 16/16 | 0/0 | 12/12 |
| Free | IO | Always allow | 16/16 | 0/0 | 12/12 |
| Free | IO | H2 | 16/16 | 0/0 | 0/12 |
| Free | OI | Legacy | 16/16 | 0/0 | 12/12 |
| Free | OI | Always allow | 16/16 | 0/0 | 12/12 |
| Free | OI | H2 | 16/16 | 0/0 | 0/12 |
| Free | both | Legacy | 32/32 | 0/0 | 24/24 |
| Free | both | Always allow | 32/32 | 0/0 | 24/24 |
| Free | both | H2 | 32/32 | 0/0 | 0/24 |
| Supported | IO | Legacy | 8/17 | 0/0 | 0/0 |
| Supported | IO | Always allow | 17/17 | 0/0 | 0/0 |
| Supported | IO | H2 | 17/17 | 0/0 | 0/0 |
| Supported | OI | Legacy | 9/17 | 0/1 | 0/0 |
| Supported | OI | Always allow | 17/17 | 1/1 | 0/0 |
| Supported | OI | H2 | 17/17 | 0/1 | 0/0 |
| Supported | both | Legacy | 17/34 | 0/1 | 0/0 |
| Supported | both | Always allow | 34/34 | 1/1 | 0/0 |
| Supported | both | H2 | 34/34 | 0/1 | 0/0 |

A denominator of zero means the class was absent. The unconditional check is a shadow comparator only. No check was allowed to start PLACE.

| H2 qualification by pickup | Poses | Groups | Median error in mm | Blackout declined | Occluded declined | Truncated declined | Eligible for A3 |
|---|---:|---:|---:|---:|---:|---:|---|
| Free | 32 | 4 | 0.376 | 1.000 | 1.000 | 1.000 | No |
| Supported | 35 | 4 | 0.769 | 1.000 | 1.000 | 1.000 | No |

The median uses supported 3D pose estimates. Fault columns show the fraction declined. No corrupted observation supplies an independent natural negative.

## Availability of different decisions

| Pickup | Admitted / lifts | Groups of seven | ≥2 valid admitted intents | Center blocked with a valid alternative | Interior calls | Valid | Invalid | Unknown | Distinct non-vetoed first commands on valid poses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Free | 32/56 | 8 | 8 | 0 | 32 | 32 | 0 | 0 | 32 |
| Supported | 34/56 | 8 | 8 | 0 | 34 | 34 | 0 | 0 | 34 |

Sibling starts have independent camera exposures. These counts tell us which choices were observable and reachable. They cannot establish what any choice would seat. A positive interior call can coexist with an invalid or unknown measured pose. Only the first positive in the recorded window contributes. The isolated PLACE command was never executed.

## Where observations were lost

### Free 

| Decision or stop | Count |
|---|---:|
| admitted | 32 |
| wrist housing | 24 |

| Reference result | Count |
|---|---:|
| accepted | 32 |
| housing clip | 24 |

The wrist housing check triggered at both lift and arrival on 24 attempts. Another 0 had a clear wrist view at lift and reached the housing limit at arrival.

### Supported 

| Decision or stop | Count |
|---|---:|
| abstain | 21 |
| admitted | 34 |
| uncertain or unsupported | 1 |

| Reference result | Count |
|---|---:|
| accepted | 35 |
| no arrival | 21 |

The wrist housing check triggered at both lift and arrival on 0 attempts. Another 0 had a clear wrist view at lift and reached the housing limit at arrival.

