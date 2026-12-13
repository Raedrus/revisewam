# Reviewing the grip forecast confirmation

The [prospective test](../plans/revision-confirmation.md) asked whether a predetermined memory substitution improves first-choice seating while preserving designated v3 wins. The [result](../reports/revision-confirmation-20261213/README.md) covers the six registered conditions in Isaac Sim. The [v1.30 handoff](V1_30.md) predates this test. The original model weights, controller code and score tables remain frozen.

## Trace a decision

| Question | Inspect | What to check |
|---|---|---|
| What gets learned? | [Base and grip transitions](../training/world_model/models.py#L116), [training losses](../training/world_model/train.py#L113) | The action-conditioned base predicts a latent lift state and a latent arrival state. The grip forecaster predicts the hand code. The sequence of transitions is prescribed. |
| What is learned from pickup practice? | [Target construction](../training/revision_adaptation/fit.py#L28), [memory](../training/revision_adaptation/adapters.py#L72), [export](../training/revision_confirmation/export.py) | Six rack-free practice resets per offset give observed grip targets. Separate rack-present calibration images set the distance cutoff. |
| What actually controls the choice? | [Routing](../training/revision_confirmation/policy.py#L28), [deployed forward pass](../training/revision_confirmation/policy.py#L75), [ranking](../training/revision_study/decide.py#L7) | Every route evaluates the base. Retrieval replaces the grip forecast on accepted starts. The fallback uses the base features and learned G. The learned placement scorer evaluates each grip on the current fixture. A fixed rule ranks three offsets. |
| Who supplies the motor actions? | [GRASP](../outputs/mini-pilot-v2/breakaway.py), [lift correction](../outputs/mini-pilot-v2/held_offset.py), [CARRY and PLACE](../training/rack_skills.py#L320) | Feedback controllers generate joint targets. Training never updates these controllers in this study. |
| What is a success? | [Settled checker](../training/fixture_seat_evaluation/terminal.py#L34), [independent geometry](../training/revision_confirmation/crosscheck.py), [attempts](../reports/revision-confirmation-20261213/attempts.csv) | Releasing and withdrawing can leave a tab high or outside the opening. The [demo](../reports/revision-confirmation-20261213/live-demo.mp4) visually appears to fail. It has [no terminal grade](../reports/revision-confirmation-20261213/demo-check.json). |
| Which claims survived? | [Gates](../training/revision_confirmation/gates.py), [paired contrasts](../reports/revision-confirmation-20261213/contrasts.csv), [draws](../reports/revision-confirmation-20261213/draws.csv) | Gated retrieval met the retention and gain criteria. Gated mean, historical forecast reuse and practice-only ridge made identical choices to it. The policy did not independently discover what to revise. |

## Git-only check

Clone with symbolic links enabled. From the root, run the following with Python 3.11.

```bash
python3 -B handoff/check_confirmation.py
```

The script checks the committed subset of the original evidence ledger, rebuilds the v3 and gated rankings from [the score export](confirmation_scores.csv), and joins each command to the seated outcome of its three independently reset executions. The 36 paired draws remain the statistical units. The 216 starts each have three model seeds and three commands. The 1,944 score rows and 1,944 physical attempts have different identifiers. The former index seed, the latter repeat.

The export contains only the two placement scores and shared transport weight per command, plus join keys. Its source is the local sealed pre-contact decisions JSON with SHA-256 `05b8b58d54e256eafca9bb16aa1f20a7b556820c6554602cfbb4d966b2a8ad95`. When that file is present the script additionally verifies its digest and compares the regenerated CSV byte for byte. Git alone permits a table audit. Full neural replay and verification of all raw hashes require the original workstation artifacts. The [implementation guide](../training/revision_confirmation/README.md) lists those dependencies. Links into untracked outputs refer to that workspace.

## Post hoc diagnostic for the world-model claim

The following calculation was added after closure. It did not influence the candidate, gates or release. Holding predicted grip codes and placement scores fixed, rank offsets once with the original transport multiplier and once without it. Neither v3 nor the candidate changed any top choice across 216 starts × 3 seeds. Ranking by transport alone yielded 196/648 seats in each seed. Every executed alternative lifted and arrived.

The candidate used memory on 66 starts and kept v3 on 150. All changes from v3 occurred where the learned grip forecast was bypassed. These are facts about the selected actions on this panel. The diagnostic leaves the base latent inputs to the fallback forecaster intact. It cannot establish that those latent transitions are dispensable or that the system learned a better motor policy.

The decisive future comparison would hold the observation packet, action set, data, experience budget and scoring protocol fixed and ask whether the learned transitions improve decisions over a direct predictor or a simple memory. Use fresh data for any confirmatory test. Treat this sample as closed.
