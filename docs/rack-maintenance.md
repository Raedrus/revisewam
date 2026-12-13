# Working on ReviseWAM without the legacy experiments

Use the [architecture master](../REVISEWAM_ARCHITECTURE_MASTER.md) (§§14, 19–21) for current scope. The “Current TD-MPC2 training” heading in the [original README](../README.md) belongs to the earlier cube task. The rack model uses the same GRASP, CARRY and PLACE routines across revisions. The proposed matched-student study has its own location, `training/revision_study/`, and fresh `outputs/revision-study-<run_id>/` directories.

## Work in the existing checkout

From the repository root, [tools/rack](../tools/rack) searches a focused set of sources without walking the recordings, vendored packages or paper library. It includes the master, shared simulation code, rack training packages, collectors, reports, diagnostic scripts and any Python modules added under `training/revision_study/`. It leaves nested commissioning and fault snapshots out of searches. Use ordinary repository search for historical work.

```bash
tools/rack files
tools/rack search 'def (start_batch|score_sensors|choices)'
# Use the activated offline environment, or select the interpreter on this host.
export RACK_PYTHON="$HOME/miniconda3/envs/lab/bin/python"
tools/rack check
tools/rack replay
```

Search uses ripgrep. Both checks require the [restored data and Python environment](../handoff/README.md) and the [December report](../reports/ReviseWAM-2026-12-12/README.md). They verify the report checksums and the 170 indexed source files first. They disable bytecode, GPU use and pytest caching. A missing or changed file is reported by path. Compare it against the original revision or archive in a separate directory before deciding whether to restore it.

- **check** runs 43 CPU tests covering splits, protocols, receipts and terminal evaluation, then replays 54 sealed Fixture C choices. It deselects only Fixture B's pre-C inode and timestamp snapshot test. That test inventories the host's training tree before Fixture C existed.
- **replay** runs the master’s D1–D3 diagnostics in a temporary directory and requires byte equality for the three CSVs, summary and parameter log. A numerical difference on another software stack needs inspection even when choices match.

## Storage after cleanup · 12 December 2026

At revision `87b841c`, local `outputs/` held 79.24 GiB. The active directory now contains **5.07 GiB** of regular files, excluding linked targets. It retains the [24 handoff roots](../handoff/rack-archive-paths.txt), the rack preview and the Round 5 folder. The robot asset, paper library and compressed research handoff remain in their original locations.

The sibling [legacy archive](../../TheOneWAM-legacy-2026-12-12/README.md) is local to this machine. It holds the only retained copies of the archived outputs on Fuwei. Keep it beside the working tree. The archive is outside Git and is separate from the December 11 rack handoff.

| Bundle | Original GiB | Compressed GiB | Regular files verified |
|---|---:|---:|---:|
| [TD-MPC2](../../TheOneWAM-legacy-2026-12-12/tdmpc2.json) | 31.62 | 9.28 | 4,485 |
| [Cube caches](../../TheOneWAM-legacy-2026-12-12/cube-caches.json) | 3.13 | 0.72 | 651 |

Compression saved **24.75 GiB** before small receipt files. Both archives passed full extraction and SHA-256 comparison before retiring the originals. This includes all 128 raw TD-MPC2 recordings and both derived caches. Original cache manifests, labels and benchmarks can be restored directly without regeneration.

The other 39.42 GiB moved by same-volume rename. The [inventory](../../TheOneWAM-legacy-2026-12-12/moves.jsonl) covers 42 directories and 23 logs, including the early fixture studies, historical cube data, upstream checkout, diagnostics and concept film. Twelve compatibility links preserve paths used by the original documentation and older scripts. Both cube datasets remain accessible through those links. Writes through a link will affect the archived copy.

Only legacy jobs need the compressed bundles. From this checkout, run the relevant command before using those jobs. The restore helper verifies checksums and refuses to overwrite existing output trees.

```bash
../TheOneWAM-legacy-2026-12-12/restore cube-caches "$PWD"
../TheOneWAM-legacy-2026-12-12/restore tdmpc2 "$PWD"
```

## Code and provenance

- **Keep the dependency chain.** [v3 adapter fitting](../training/breakaway_hold_repair_v3/fit_adapter.py) imports v2 data helpers. [v3 pickup](../training/breakaway_hold_repair_v3/pickup_policy.py) imports guide reversal and known geometry. [Fixture B](../training/fixture_b_zeroshot/protocol.py) uses the first repair for historical disjointness. [Fixture C](../training/fixture_c_milestone2/scene_runner.py) loads specific Python files from `outputs/mini-pilot-v2/` and `outputs/full-pool-collection-v2/`. All 53 tracked Python and shell files under outputs belong to handoff roots. Seven groups of identical, nonempty tracked scripts are historical copies with distinct paths.
- **Leave old entry points out of rack work.** Of 55 top-level `training/*.py` scripts, only `rack_skills.py` was needed in the isolated run. The other 54 include TD-MPC2, native diagnostics, pilot and round scripts, grasp and grounded-joint experiments, plus the earlier `qualify_rack_gate0.py`. No imports of those 54 appeared in 151 scanned Python files. They total only 390,279 bytes and all appear in [Fixture B's historical inventory](../training/fixture_b_zeroshot/common.py). Keep them in place.
- **Keep shared simulation files.** The rack scene inherits from [scene.py](../sim/scene.py). Pool seals include that module and [cameras.py](../sim/cameras.py). The cube collector and recorder are separate, but [run_scene.sh](../run_scene.sh) supports both the cube and rack preview. Old launchers contain host-specific paths. Use a fresh launcher for new work.
- **Preserve the source index.** Both root README and development ledger are hashed. Fixture C also seals the ledger. The [Round 5 summary](../outputs/grasp_grounded_round5/README.md) was the sole indexed file missing from both Git at `87b841c` and the handoff archive. The new ignore exception exposes just that document for inclusion with future handoffs. Its linked historical videos and data remain local. The master editions, report package and build script also need to accompany that revision.
- **Safe housekeeping performed.** Removed 27 ignored generated files (222,581 bytes) from the root pytest cache and the simulator and handoff bytecode caches. Preserved training and sealed output bytecode included in historical snapshots. Preserve the `outputs/paper-notes` compatibility link. Avoid blanket removal of ignored files.

## Verification boundary

The handoff SHA-256 matched. A temporary copy used the nine rack training packages, `rack_skills.py`, five shared simulator modules, plans, context and handoff files, the December report and only the archive’s `outputs/` subtree. The same tests and replay passed there and in the live checkout. D1 matched all 222 primary choices across 74 starts and three seeds. The 888 choice rows, 2,664 branch rows, 288 crop substitutions, summary and weight log matched byte for byte. The isolated source check detected the missing Round 5 document and passed after adding that document alone.

These checks cover recorded decisions and evaluation. They did not launch Isaac Sim, retrain a model, rebuild the cube caches or verify a fresh Python installation.
