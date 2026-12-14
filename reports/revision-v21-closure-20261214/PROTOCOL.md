# M2 and M3 decision protocol

This development study examines a frozen candidate. The [architecture](../../REVISEWAM_2_1_ARCHITECTURE_DESIGN.md), [instruction on training access](../revision-v21-20261214/TRAINING_BOUNDARY.md) and [new registration](../../plans/revision-v21-closure.json) govern the decisions. The [prior development record](../revision-v21-20261214/README.md) remains a separate result.

## Sequence and information boundary

1. **A1, historical diagnosis.** Replay the original [42 qualifications](../revision-v21-20261214/QUALIFICATION.md) at lift and arrival. Lock the new numbers before joining previously recorded sensor credits. [The comparison](A1.md) tests command limits and visibility. Neither old sensor calls nor old physical grades supply new parameters.
2. **A2, fresh handoffs.** The [allocation](A2-assignments.json) crosses four new reset groups, two racks, two pickup conditions and seven commands. Free means an unobstructed pickup. The second condition uses the level 2 mm support and 16 mm stop. IO and OI reverse the guide layout. Each sibling gets fresh RGB and joint readings. The [worker](../../training/revision_v21_closure/collect.py) invokes the frozen recurrent GRASP and CARRY actors, including the pre-opening adjustment computed from lift pixels. It stops at CARRY, before any PLACE call. Declining a total change over 12 mm is mandatory. No tail of the trajectory is generated to fill in a refusal.
3. **Decision lock.** [The reader](../../training/revision_v21_closure/measure.py) checks the motor packets, guard responses, issued targets and fitted CARRY endpoints. H2 receives wrist RGB, workspace RGB and five joint observations through a fixed-size pipe. No fixture name, intent label, outcome, oblique image, object state or experiment identifier is sent. The readback independently reconstructs the H2 vector used for the center-error test. Legacy, unconditional admission and H2 are compared on the same terminal packets. Blackout, wrist truncation and occlusion are derived checks and supply no extra independent samples.
4. **Independent measurement.** Natural arrivals and selected earlier packets are shuffled together. A blind visual reader judges possession from the two RGB views. A separate procedure fits the wrist and an additional oblique view, checks the projection into the workspace view and applies the original measured-joint and 10 mm optical test. It can return unknown. The two procedures share some image evidence. This is an optical reference, with potential common errors. It cannot certify a simulator ground-truth pose. The simulator supplies physics and camera rendering, with the inherited environment setup check. These handoff-only starts have no terminal seating grade. The earlier inspector-trained reviewers have no role here.
5. **A3 eligibility.** The [original handoff criteria](../../plans/revision-v21-handoff.json) apply per pickup family. At least eight supported poses, four reset groups and two known invalid natural arrivals are required. H2 must accept at least 75% of known valid cases, admit no known invalid or unresolved cases, keep median center error at most 3 mm and decline at least 90% of blackouts. In contrast, [joint motor qualification](../../plans/revision-v2-acquisition.json) counts admitted arrivals per lift. Its 75% floor has a different denominator. [The enrollment function](../../training/revision_v21_closure/nominal.py) rebuilds the first decision before admitting even a restricted comparison. A passing handoff alone cannot qualify an entire motor system.
6. **B1 and B2.** A seven-command set can show how many options reach a valid handoff. Only a later independently qualified motor panel can establish repeatable seating rescues. For a possible skill switch we save up to twelve regular CARRY camera exposures after reaching the observable station neighborhood. The [capture rule](../../plans/revision-v21-closure-handoff.json) uses a 48 mm tip neighborhood, measured height and jaw gap. This is only a recording window. The unchanged 10 mm H2 rule still controls whether the held tab qualifies. Stop scanning after the first approval. Exclude a terminal-only call from the interior count. For an interior approval compare the first isolated PLACE command to the actual next CARRY command on the same history. The number of ticks remaining is computed retrospectively. Neither it nor the independent measurement reaches the decision. The [comparison](../../training/revision_v21_closure/switch.py) cannot issue a robot command.
7. **Limits.** [Descriptive accounting](../../plans/revision-v21-closure-feasibility.json) cannot change the registered decision. No trial can be retried for a better answer. No archived diagnostic or fresh A2 observation is available as a training example. RQ3 still requires a blind choice among KEEP and repairs followed by independent verification and retention. Phase E stays sealed.

## Reproduction

From the project root, the portable verification uses Python 3.11 or newer and the standard library.

```bash
python3 -B handoff/check_closure21.py
```

On the experiment machine, check all raw seals and run both generations of tests alongside the new suite.

```bash
python3 -B handoff/check_closure21.py --local
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$HOME/miniconda3/envs/lab/bin/python" -B -m pytest --import-mode=importlib -q \
  training/revision_v2/tests training/revision_v21/tests training/revision_v21_closure/test_closure.py
```

The [packager](../../handoff/pack_closure21.py) checks all 549 files of the existing development overlay and creates a separate ZIP relative to commit `e2444081d77e7239e0b6190edc28af700a385777`. It rehashes all extracted members and runs the portable validators from the clean tree. The package excludes the simulator, model weights and complete sensor archives. Those remain on the lab machine. The local evidence directory for this study is `outputs/revision-v21-closure-20261214`. The sensor journals and pre-existing models are needed for full replay. An independent rehash verifies consistency with saved receipts on a trusted host.
