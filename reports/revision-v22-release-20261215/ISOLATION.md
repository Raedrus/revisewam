# Same-command diagnostic

**Matching upstream commands did not reliably reproduce the same measured hold.** Of 24 fresh pairs, all 24 had identical accepted GRASP and CARRY targets. Twelve met the registered entry tolerances. Only nine had identical five-tick entry joint histories. None had identical entry image pairs. No repeatable regression was established. The center-grasp loss on OI remains unresolved and the original retention decision stands.

[Protocol](../../plans/revision-v22-shared-prefix.json) · [Signed allocation](matched-place-allocation.json) · [Source ledger](matched-place-sources.json) · [All comparisons](matched-sensors.json)

The separate diagnostic used four new independent parent groups. Each was crossed with both racks and the three registered grips. The first arm ran the frozen learned actors. After its record was signed, the second reset repeated only its accepted commands through CARRY. The second arm then obtained its own camera views and measured joints, passed the same entrance checks and ran its own frozen PLACE actor. The study balanced which actor received the replayed prefix. It supplied 48 additional starts, including 24 assisted prefixes. It used no qualification trajectory or simulator grade. It supplies no independent whole-task or selection credit.

Entry matching required both admissions, identical commands, hand-relative center within 0.5 mm, relative orientation within 1°, tip position within 0.5 mm, tip rotation within 0.5° and jaw gap within 0.2 mm. Median measured differences were 0.279 mm, 0.929°, 0.001 mm, 0.0002° and 0.047 mm respectively. Camera-estimation noise and physical grip variation can both contribute. The data cannot separate them.

| Rack and offset at 13 mm | Close entries / 4 | Original wins / 4 | Refit wins / 4 | Close gains | Close known losses | Close unknowns |
|---|---:|---:|---:|---:|---:|---:|
| IO −12 | 2 | 0 | 4 | 2 | 0 | 0 |
| IO 0 | 2 | 1 | 4 | 1 | 0 | 0 |
| IO +22 | 1 | 0 | 3 | 1 | 0 | 0 |
| OI −12 | 3 | 3 | 4 | 1 | 0 | 0 |
| OI 0 | 2 | 0 | 3 | 1 | 0 | 0 |
| OI +22 | 2 | 0 | 2 | 1 | 0 | 1 |

Only OI −12 met the three-pair minimum for interpreting lack of replication. The refit received four positive calls in that cell and the original received three. For OI 0, the original won zero of four. There was no original win to protect in that cell. A missing counterexample in this small diagnostic cannot erase the observed qualification loss.

Verification reproduced all 18,721 learned calls and accounted for 29,479 writes including the assisted prefixes and settlement. The first attempt to register the intervention was rejected before any start, because the proposed actor-lane helper could not allocate an intervention. The final signed registry uses the routing lane and permits screening only. The [implementation](../../training/revision_v22/shared_prefix.py) and [tests](../../training/revision_v22/tests/test_shared_prefix.py) preserve that boundary.
