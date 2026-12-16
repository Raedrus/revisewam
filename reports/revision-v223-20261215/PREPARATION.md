# Phase C · Preparing compatible training records

**42 historical free pickups were staged and verified.** Each has a separate reset, lift and arrival packet. These are raw inputs for a later, separately authorized reader. No task model was fitted or updated. The 28 fresh validation starts remain excluded from training.

[Preparation scope](../../plans/revision-v223-archive-preparation.json) · [Source lock](archive-authority.json) · [Manifest](archive-manifest.json) · [Extraction code](../../training/revision_v223/archive.py) · [Existing inventory](../revision-v222-20261215/eligibility.json)

## What is ready

Groups 0, 2 and 4 of the historical A_fit archive used free pickup, the same upstream GRASP and CARRY weights, and the same seven public offset/height pairs as Candidate B. Each group contains two executions per command. We retained every assigned free pickup in those groups. The other three earlier training groups used supported pickup. They remain separate. No historical diagnostic, opportunity, validation or inspector-trained data entered the packets.

| Sensor time | Payload available to the corresponding model | Count |
|---|---|---:|
| Reset | Two-view 12,288-D DINOv2 key, five 9-joint readings, localized 6-D grasp intent and public station goal | 42 |
| After lift | 128 × 128 wrist hand crop, four consecutive finger descriptors from five joint samples and 16 hand-only DINOv2 tokens | 42 |
| After carry | Same hand-only schema at the actual arrival exposure | 42 |

The three stores have distinct paths. Timing, source hashes, outcomes, slot identifiers and parent identity belong to the trusted manifest, outside the payload. Separate files help enforce the data split. A future learner must still receive only its authorized tensor interface. The older raw data remain immutable. The extractor verifies policy identity, sensor localization, stored commands, camera boundaries and hand input shape. It never exports a fictitious reader target.

## What remains before a task fit

1. **Qualification.** Preserve the frozen Candidate B bundle and the two documented false RGB seats. Resolve the outstanding family evidence and the independent blind optical challenge under [§6 of the master](../../REVISEWAM_2_2_ARCHITECTURE_DESIGN.md). This study did not call the reviewer. Do not use simulator labels to qualify a training target. Keep unresolvable cases unknown.
2. **Old placements.** The audited 96 historical B_old_fit assignments used another PLACE decoder. They remain excluded. Independently register P1 prepared holds, with matched fixture alternatives and eligible clear geometric misses. Store anonymized hand and fixture evidence, predicted P1 effects, and separate measured opening, withdrawal and qualified seating masks. Hide preparatory commands and setup. Allocate validation parents separately. No authorized P1 placement fit data were found.
3. **Old pickups.** The [dictionary](../../training/revision_v22/archive.py) requires at least two independent parents per supported coarse cell. [Four-fold cross-fitting](../../training/revision_v22/forecast.py) needs at least four other parents. The three staged parents alone cannot meet both requirements. Even with complete coverage, at least three additional compatible training parents are needed if all three existing parents are admitted. Six total is only a lower bound. Eligibility and cell coverage must be checked after sealing the old reader. Keep A_valid and A_access separate. Never turn this experiment's held starts into replacements.
4. **Actual route training.** There are zero dedicated route_fit assignments in the audited schedules. Collect disjoint old-task ordinary, interrupted and mixed-entry prefixes with feasible alternatives under the same policies. Log the selected option, exact goal, all commands and measured successor. Train only on executed outcomes. Reserve support calibration and route challenge separately. An offset comparison alone cannot establish a skill switch.
5. **Revision.** Freeze the resulting old task, roles and archives before revealing any novel constraint. Reread only authorized old raw hands using the frozen reader export. Keep direct, retrieval, fixed-code, no-reread and shuffled controls. Both earlier rack screens are familiar development geometry.

These are prerequisites for a later registration. No new placement or route slot was spent. The present study supplies no deployment or confirmation authority.
