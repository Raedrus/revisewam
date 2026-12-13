"""Read-only registry for the three archived rvq-v3 teachers (§§14, 20).

The adapter is checked for lineage only. It is never attached to a new student.
"""
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
import json
from pathlib import Path

import torch

from training.guide_reversal.model_eval import SeatingHead
from training.world_model.models import (
    BaseWorldModel, FixtureEncoder, GripReader, GripTransitionAdapter, SeatingScorer,
)

ROOT = Path(__file__).resolve().parents[2]
WM = "outputs/wm-full-v1"
V3 = "outputs/breakaway-hold-repair-v3"
SEEDS = (0, 1, 2)
# Pin the outer seals as well as checking all their references. The adapter
# seals transitively bind downstream-seal.json and pool-a-membership.json.
_PINS = {
    f"{WM}/checkpoint_verification.json": "6c4e1a8f92da8d6d0f42532dac6c6f43a2306697037ba308faa57db4a741adca",
    "outputs/breakaway-hold-repair-v2/results/verification.json": "bc3b1eb872269d349c588f689cdb1626681634ca1eb83fdda22c32b390792735",
    "outputs/breakaway-hold-repair-v2/models/adapter-seal.json": "d09bffe8ff2b2f0d3f15522ee935c34cfcad03e06ff9b98b13f4c895500a698a",
    f"{V3}/results/verification.json": "2dd6f4dec6913af169369782b21d0e9e9a28c3b52f6934a16cbe45296b528829",
    f"{V3}/models/adapter-seal.json": "c9a20eb185a928003cf45516241b3d85fce7ef0d237f3f931e4751f4662a5a58",
    f"{V3}/splits.json": "446bebefb865ed23cd8a7ad4314cfc0b194b5164bee458c2b1861ab92545c3fb",
    "training/world_model/models.py": "3de3d3c2331d5bfa7ed38d3c4fb2a9bd593dfadcbdd116a254f4cd0a2db08f50",
    "training/guide_reversal/model_eval.py": "83f74ad30a00b43b55b6acce8754fe76aad8042e17e17df89594154e327e1181",
}


def _verify(root, entries):
    for name, expected in entries.items():
        with (root / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {root / name}")


def _read(path):
    return json.loads(path.read_text())


def verify_parents():
    """Check model seals for every seed without opening any execution labels."""
    _verify(ROOT, _PINS)
    rows = _read(ROOT / WM / "checkpoint_verification.json")
    bases = {row["seed"]: row["sha256"] for row in rows}
    if len(rows) != 3 or set(bases) != set(SEEDS):
        raise ValueError("Incomplete base checkpoint seal")
    _verify(ROOT / WM, {f"seed_{s}/bundle.pt": h for s, h in bases.items()})
    for version in (2, 3):
        root = ROOT / f"outputs/breakaway-hold-repair-v{version}"
        results = _read(root / "results/verification.json")
        adapter = _read(root / "models/adapter-seal.json")
        _verify(ROOT, results["sources"])
        _verify(root, results["results"])
        _verify(ROOT, adapter["sources"])
        _verify(root, adapter["outputs"])
        downstream = _read(root / "models/downstream-seal.json")
        _verify(root, downstream)
        _verify(ROOT, _read(root / "models/fit-sources.json"))
    membership = _read(ROOT / V3 / "models/pool-a-membership.json")
    _verify(ROOT / "outputs/pool-a-v1", {"groups.json": membership["sha256"]})
    return {
        s: {
            "base": bases[s],
            "reader_head": downstream[f"models/rvq-v3/seed-{s}.pt"],
            "adapter": adapter["outputs"][f"models/rvq-v3/adapter-seed-{s}.pt"],
            "sensor_source": adapter["sources"]["training/world_model/dataset.py"],
            "membership": adapter["outputs"]["models/pool-a-membership.json"],
            "splits": _PINS[f"{V3}/splits.json"],
        } for s in SEEDS
    }


def _validate_pair(seed, lineage, repaired, adapter):
    if (repaired["seed"], repaired["arm"], repaired["base_bundle_sha256"]) != (
        seed, "rvq-v3", lineage["base"]
    ):
        raise ValueError(f"rvq-v3 head pairing mismatch for seed {seed}")
    if (adapter["seed"], adapter["base_bundle_sha256"], adapter["reader_checkpoint_sha256"]) != (
        seed, lineage["base"], lineage["reader_head"]
    ):
        raise ValueError(f"rvq-v3 adapter pairing mismatch for seed {seed}")


def tensor_hash(tensor):
    """Hash logical tensor content, including shape and dtype, across devices."""
    data = tensor.detach().contiguous().cpu()
    digest = sha256(str((data.dtype, tuple(data.shape))).encode())
    digest.update(data.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


@dataclass(frozen=True)
class Teacher:
    seed: int
    base: BaseWorldModel
    reader: GripReader
    head: SeatingHead
    _lineage: dict = field(repr=False)
    _initial: dict = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_initial", self.hashes())

    @property
    def provenance(self):
        return dict(self._lineage, seed=self.seed, arm="rvq-v3",
                    sensor="symmetric_v2/arrival-wrist/128/last4-fingers-7-8-sum")

    @property
    def digest(self):
        return sha256(json.dumps(self.provenance, sort_keys=True).encode()).hexdigest()

    def hashes(self):
        """Return fresh SHA-256 values for all parameters and persistent buffers."""
        return {
            f"{prefix}.{key}": tensor_hash(value)
            for prefix, module in (("base", self.base), ("reader", self.reader), ("head", self.head))
            for key, value in module.state_dict().items()
        }

    def assert_frozen(self):
        for module in (self.base, self.reader, self.head):
            if any(m.training for m in module.modules()) or any(
                p.requires_grad or p.grad is not None for p in module.parameters()
            ):
                raise RuntimeError("Teacher must remain frozen and in evaluation mode")
        if self.head.nest_only or self.hashes() != self._initial:
            raise RuntimeError("Frozen teacher changed since loading")


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_teacher(seed: int, device="cpu") -> Teacher:
    """Load the requested seed after checking all three sealed adapter lineages."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Teacher seed must be 0, 1 or 2")
    lineage = verify_parents()
    folder = ROOT / V3 / "models/rvq-v3"
    bundle = _load(ROOT / WM / f"seed_{seed}/bundle.pt")
    cfg = bundle["config"]
    if (bundle["seed"], cfg["z_dim"], cfg["c_dim"], cfg["v_dim"], cfg["use_base_z"]) != (
        seed, 64, 4, 32, False
    ):
        raise ValueError(f"Base pairing or configuration mismatch for seed {seed}")
    # Preserve the learner's initialization stream while constructing modules.
    with torch.random.fork_rng(devices=[]):
        adapter = GripTransitionAdapter(c_dim=4, z_dim=64)
        for s in SEEDS:
            repaired = _load(folder / f"seed-{s}.pt")
            state = _load(folder / f"adapter-seed-{s}.pt")
            _validate_pair(s, lineage[s], repaired, state)
            adapter.load_state_dict(state["adapter"])
            if s == seed:
                selected = repaired
        base = BaseWorldModel(z_dim=64)
        reader = GripReader(c_dim=4)
        head = SeatingHead({
            "fixture_enc": FixtureEncoder(v_dim=32),
            "scorer": SeatingScorer(c_dim=4, v_dim=32, z_dim=64, use_base_z=False),
        })
        for model, weights in ((base, bundle["base_model"]), (reader, selected["reader"]),
                               (head, selected["head"])):
            model.load_state_dict(weights)
            model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    return Teacher(seed, base, reader, head, lineage[seed])
