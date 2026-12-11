"""Fresh workspace paths and receipt handling."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path

from .diagnose_archived import OUT, ROOT, START_RGB, digest, read, verify, write

CODE = Path(__file__).resolve().parent
PYTHON = "/home/rae/miniconda3/envs/lab/bin/python"
KEY = "fixture-b-zeroshot-v1"
ENV = {"PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
       "PYTHONDONTWRITEBYTECODE": "1"}
GOAL = {"right": [.340, .115, 0.], "left": [.340, -.115, 0.]}
START_FILES = (*START_RGB, "encoders.npz")
BRANCH_FILES = {
    "trials": ("lift-wrist.png", "arrival-workspace.png", "arrival-wrist.png", "encoders.npz", "record.json"),
    "scoring": ("settled-workspace.png", "settled-outcome.png"),
    "audit/trials": ("ground-truth.json", "outcomes.json"),
}
PROTECTED = (
    *("outputs/" + name for name in ("wm-full-v1", "pool-a-v1", "pool-b-fixture-a-v1",
     "sealed-transfer-v1", "guide-reversal-v1", "known-geometry-vq-v1", "breakaway-hold-repair-v1",
     "breakaway-hold-repair-v2", "breakaway-hold-repair-v3", "breakaway-hold-repair-v3-replay",
     "fixture-a-terminal-gt-audit")),
    *[str(path.relative_to(ROOT)) for path in sorted((ROOT / "training").iterdir()) if path != CODE],
)


def seal(root, names):
    return {str(name): digest(root / name) for name in names}


def atomic_write(path, data):
    temp = path.with_suffix(".tmp")
    write(temp, data)
    os.link(temp, path)
    temp.unlink()


def load_local(name, relative_path):
    spec = spec_from_file_location(name, ROOT / relative_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_start(scene_id):
    folder = OUT / "starts" / scene_id
    receipt = read(folder / "receipt.json")
    if set(receipt) != set(START_FILES):
        raise ValueError(f"Incomplete common start receipt for {scene_id}")
    verify(folder, receipt)
    return folder


def verify_decisions(manifest):
    path = OUT / "decisions.sha256.json"
    hashes = read(path)
    required = {"decisions.json", "decisions-issued.json", "precommit.sha256.json",
                *[f"starts/{job['scene_id']}/receipt.json" for job in manifest["scenes"]]}
    if set(hashes) != required:
        raise ValueError(f"Decision seal membership differs from the precommit: {set(hashes) ^ required}")
    verify(OUT, hashes)
    return digest(path), read(OUT / "decisions.json")


def receipt_files(tid):
    return [f"{folder}/{tid}/{name}" for folder, names in BRANCH_FILES.items() for name in names]


def verify_branch(scene, tid, command, decision_hash):
    path = OUT / "audit/attempts" / tid / "receipt.json"
    info = read(path)
    decision_time = (OUT / "decisions.sha256.json").stat().st_mtime_ns
    if (info["scene_id"], info["trial_id"], info["command_mm"], info["decision_seal_sha256"]) != (
        scene, tid, command, decision_hash
    ) or info["started_ns"] < decision_time or path.stat().st_mtime_ns < info["started_ns"]:
        raise ValueError(f"Branch chronology or identity check failed for {tid}")
    if set(info["files_sha256"]) != set(receipt_files(tid)):
        raise ValueError(f"Incomplete branch receipt for {tid}")
    verify(OUT, info["files_sha256"])
    return path


def protected_snapshot():
    """Inventory paths, inode metadata, and content hashes without changing archives."""
    result = {}

    def visit(path):
        info = path.lstat()
        entry = [info.st_mode, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
        if path.is_symlink():
            entry.append(os.readlink(path))
        elif path.is_file():
            entry.append(digest(path))
        result[str(path.relative_to(ROOT))] = entry
        if path.is_dir() and not path.is_symlink():
            for child in sorted(path.iterdir()):
                visit(child)

    for relative in PROTECTED:
        visit(ROOT / relative)
    return result
