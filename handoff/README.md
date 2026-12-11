# Reproducing the rack manipulation pipeline

Use a Linux checkout. Git supplies the simulation and learning code, experiment protocols, written reports, and project reading notes. The companion file `rack-research-2026-12-11.tar.zst` supplies the frozen Pool A and B records, upstream and repaired model weights, fixture trials and receipts, the Panda USD, and the offline paper library. Obtain that file from the project owner. The [archive list](rack-archive-paths.txt) records its scope. Earlier cube experiments and the separate historical TheOneWAM-build workspace have their own records outside this rack archive.

## Offline setup

Use Python 3.11 and PyTorch 2.7.0. The reference host used the cu128 build. A CPU installation suffices for the archived decision check. In an activated Python environment, run from the checkout root:

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r handoff/requirements-offline.txt
python -m pytest -q training/fixture_seat_evaluation/test_terminal.py
```

Place the companion file under `handoff/`. In a fresh checkout, verify its checksum and extract with GNU tar and zstd. Keep the timestamps in the archive. Some historical receipts check the order of capture and scoring. Extract before developing local changes because a few frozen collector scripts are in both Git and the archive.

```bash
(cd handoff && sha256sum -c rack-research-2026-12-11.sha256)
tar --zstd -xf handoff/rack-research-2026-12-11.tar.zst
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m handoff.replay_choices
```

The replay verifies the archived model and decision seals, loads the three seed checkpoints, and recomputes all 54 primary grasp choices on the 18 Fixture C confirmation starts. It uses pre-pickup RGB, encoders and public commands. The comparison is against the sealed choices. Physical seating outcomes are in the separate evaluation reports.

## Train from the recorded pools

Use a fresh output name. The reference training run used a CUDA-enabled PyTorch installation. The [runtime inventory](../handoff-runtime-2026-12-11.json) lists installed versions. Pool A has 180 rack-free pickup/transport episodes. Pool B has 144 Fixture A placements with prepared holds and recorded outcomes.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m training.world_model.train --mode full \
  --pool-a outputs/pool-a-v1 --pool-b outputs/pool-b-fixture-a-v1 \
  --out outputs/my-wm-run --seeds 0 1 2 --epochs 35
```

This trains the original model and matched controls. The guide reversal and breakaway-hold studies add downstream placement data and revise the model in stages. Their code and command histories are in [guide reversal](../training/guide_reversal), [known geometry](../training/known_geometry_vq), and the [final repair](../training/breakaway_hold_repair_v3). Use the [final repair report](../outputs/breakaway-hold-repair-v3/results/REPORT.md) and its accompanying receipts to follow the exact sequence.

## Collect fresh physical trials

Use an NVIDIA RTX-capable Linux machine for Isaac Sim cameras. The recorded stack used Isaac Sim 5.1.0.0, Isaac Lab 2.3.2 at revision `37ddf626871758333d6ed89cf64ad702aef127d0`, and PyTorch 2.7.0+cu128. Activate a compatible Isaac Lab environment. From the restored checkout:

```bash
export ISAAC_PYTHON="$(command -v python)"
export PYTHONPATH="$PWD"
./run_scene.sh --fixture A --rack-side right --lip-end near --width 1280 --height 960
```

The production collector and qualification launcher live in [full-pool-collection-v2](../outputs/full-pool-collection-v2). Some historical launchers embed the original project root and Python path. For a new experiment, use a fresh output directory and a working copy of the launcher with your paths. Keep the archived code byte-for-byte for receipt verification. The hashes also cover the historical development ledger. Sealed evaluation drivers deliberately refuse to issue choices twice in a completed run directory.
