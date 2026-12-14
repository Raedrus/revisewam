# Independent learned motor qualification

**P1 passed the nominal development motor floor.** It seated 15 of 42 assigned attempts, or 35.7%. The independent physical evaluator agreed with the sensor outcome on every attempt. The descriptive bootstrap interval over six whole reset draws was 31.0% to 40.5%. These intervals apply to this seven-intent assignment, with three IO and three OI parents. The earlier 16/24 development screen used a different three-intent mix.

| Assigned pickup, x and height in mm | IO | OI | Total seated |
|---|---:|---:|---:|
| −12, 13 | 0/3 | 3/3 | 3/6 |
| 0, 13 | 3/3 | 3/3 | 6/6 |
| +12, 13 | 3/3 | 0/3 | 3/6 |
| +12, 17 | 3/3 | 0/3 | 3/6 |
| +22, 13 | 0/3 | 0/3 | 0/6 |
| +32, 13 | 0/3 | 0/3 | 0/6 |
| +32, 17 | 0/3 | 0/3 | 0/6 |

All 42 reached the measured handoff and withdrawal height. On 27 attempts the fingers stayed closed. All 15 confirmed openings ended in sustained clear withdrawal and verified seating. There were no observed post-opening execution failures. The absence of clear misses leaves no negative example for conditional seating. A withheld opening counts against task performance, and its hypothetical seating result is unknown.

All 22,655 decisions passed the isolated output, guard and applied-command checks. The first complete trajectory on each rack had nonzero command response to an individual visual intervention for each skill on common recorded states. That demonstrates input sensitivity. The [separate live controls](CONTROLS.md) measure the effects of replacing each visual input. No correction teacher or release override ran in these 42 attempts. The controller still scheduled the three learned actors in order. The centered command seated on every assigned draw, leaving no observed room for better first-choice seating in this sample.

See the [nominal protocol](../../plans/revision-v21-qualification.json), [sensor decision and individual checks](actor_qualify.json) and [independent physical scoring](actor_qualify-external.json).
