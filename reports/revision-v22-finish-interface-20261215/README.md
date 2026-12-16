# ReviseWAM 2.2 · PLACE finish interface

[Why the correction is needed](../revision-v22-finish-20261215/README.md) · [Protocol](../../plans/revision-v22-finish-interface.json) · [Numerical result](result.json)

We changed two training and inference interfaces in separate versioned files. The original actors, demonstrations, failed refits and histories are unchanged.

1. [The demonstration loss](../../training/revision_v22/finish_learning.py) keeps every demonstrated movement. Its event mask removes completion credit when the recorded instructor reached a command limit before its target. The code checks the source, episode length and all eight overlapping chunk positions. An absent episode stays absent.
2. [The finish readout](../../training/revision_v22/finish_head.py) uses six current sensor features from each member's normal actor state. It averages learned finish-versus-continue margins. The original three-member ensemble supplies the abort margin, computed after averaging. The new non-abort logits have maximum zero. The abort logit is the old abort logit minus the old maximum non-abort logit. This preserves the exact abort boundary, including ties. The output logits are for categorical action decisions. This calculation does not preserve probability calibration.

The interface has no command-count limit, goal-height threshold, forced jaw action, grip ID, simulator observation, camera grade or fallback controller. The instructor's 110 mm target is used offline to determine whether an old label was observed. No fixed finish height is passed to the actor.

## Verification

The [raw check](../../training/revision_v22/finish_interface.py) rebuilt the teacher labels and readouts independently on both runs. All 56 signed assignments were accounted for. The 48 demonstration sequences supplied 10,549 measured decision states and 84,392 event predictions across eight chunk positions. The mask covered 256 unsupported event entries. No supervised action-output gradient or veto decision changed. The largest difference between the float32 first-row margin and the earlier double-precision calculation was 0.00000362 or less. No first-row classification differed.

These checks compare the gradient of the loss with respect to the decoded motion outputs at fixed weights. Changing event supervision can change shared parameters and hence future motion after optimization. The isolated interface has no deployed checkpoint, live execution receipt, or motor qualification. No new trial was launched. A separate study must compare the re-trained policy on fresh starts, including motion response, retention and abort behavior. It cannot use an earlier failed fold as a candidate.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$HOME/miniconda3/envs/lab/bin/python"
"$py" -B -m training.revision_v22.finish_interface verify
"$py" -B -m training.revision_v22.run tests
```

The check needs the [original archives](../../handoff/V2_2_CONTINUATION.md), CUDA and the original lab environment. It fits the small readouts in memory, compares against the frozen diagnostic and writes no policy file. Keep the instructor and training archive outside the deployment process.
