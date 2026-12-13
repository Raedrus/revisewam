# Where does the pre-pickup grip forecast lose the effect of restricted motion?

Offline development only under master v1.8 §§3, 11, 14, 17–18. No new motion, controller or deployed parameter changes. No reserved confirmation sets. Keep left alignment (12 paired resets), local transfer (3 deliberately local pairs) and right retention (12 starts) separate. These are previously examined data. No fitting to any of them. Recheck original decisions and measured grips for all three seeds and all actions, including failures.

## Frozen replay

Trace the two parallel input paths. Compare pooled RGB, early and final convolution maps, grid and keypoints, projected workspace and wrist, fused state, frozen base, GRASP, CARRY and forecast. At each layer, fit a diagnostic ridge decoder for the frozen reader's arrival code using only the 144 training pickups, separately per command and goal. Center features on training rows and scale by total RMS radius with ridge 0.1. Evaluate on 36 original development pickups and each left set. Compare close minus free matched starts in the old set and long minus short in rack scenes. Report error against the zero-change prediction, signed projection along the observed change, and unscaled forecast error. Check whether paired changes have repeatable direction across resets within each task separately. Consistency alone can reflect visual identity. Include both a no-feature comparator and actual v3, plus a zero-coordinate intervention. Swap the two workspace paths independently between matched scenes at fixed wrist, command, goal and joints. Check the scorer on the measured versus estimated grip and isolate the fixture image at fixed grip and transport.

## Independent offline comparisons

Use separately initialized G copies, never the incumbent. Use identical initial tensors, training records, update order, dropout seed and 45 epochs of eight batches of six matched triplets per seed. For each reset, goal and command use near stop, far stop and free. Keep the frozen base and both auxiliary losses in all arms. AdamW 0.001 and decay 0.0001, gradient norm 5, no augmentations, no checkpoint selection. Compare standard training with the following single changes to the workspace branch or objective.

- Suppress the two coordinate channels, preserving keypoints.
- Suppress both coordinates and keypoints, leaving a spatially pooled CNN.
- Reduce the last stride to one for 16 × 16 features, with 4 × 4 max pooling to the original grid size.
- Add MSE on predicted versus observed arrival differences within each training triplet, averaged over its three pairs, weight 1.
- Add 0.1 times smooth L1 error on the frozen scorer logit difference across two compatible TRAIN nests per supported pickup. Use the first two different nest images from the sealed pilot draw sequence for each supported pickup. Give unsupported pickups only the standard grip loss. These are synthetic teacher comparisons without seat labels.

Keep final checkpoints and report each seed, archive development error, matched change error, all first choices and retention. A useful lead must improve rack change error and first-choice counts against the matched control on alignment in at least two seeds, keep right and local choice counts in every seed, and avoid increasing mean original development MSE by more than 10%. A lead is not a deployment decision. Report failures without tuning. This tests a limited set of encoders and losses, not all architectures or pretraining.
