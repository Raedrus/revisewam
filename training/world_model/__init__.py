"""TheOneWAM downstream-driven upstream world-model revision package.

Strictly sensor-only PyTorch implementation supporting:
- Base 2-step world model (E, F_grasp, F_carry) trained on Pool A
- Downstream Grip Reader R, Fixture Encoder V, Seating Scorer Q trained on Pool B
- Retroactive relabeling of Pool A and Grip Transition Adapter G
- Matched ICML controls (frozen-base, fixed-latent replay, joint fine-tuning,
  same-target direct RGB ranker, trained no-grip ablation)
- Sealed pre-pickup inference, 3-point rollout diagnostics, and causal grip swaps
"""

from .dataset import (
    GRASP_SCALE_MM,
    IMG_SIZE,
    PICKUP_WS_CROP_FRAC,
    WRIST_HAND_CROP_FRAC,
    WRIST_START_CROP_FRAC,
    EndToEndEvalDataset,
    PoolADataset,
    PoolBDataset,
    group_split_ids,
)
from .models import (
    BaseWorldModel,
    FixtureEncoder,
    GripReader,
    GripTransitionAdapter,
    NoGripSeatingScorer,
    SeatingScorer,
)

__all__ = [
    "IMG_SIZE",
    "WRIST_HAND_CROP_FRAC",
    "WRIST_START_CROP_FRAC",
    "PICKUP_WS_CROP_FRAC",
    "GRASP_SCALE_MM",
    "PoolADataset",
    "PoolBDataset",
    "EndToEndEvalDataset",
    "group_split_ids",
    "BaseWorldModel",
    "GripReader",
    "FixtureEncoder",
    "SeatingScorer",
    "NoGripSeatingScorer",
    "GripTransitionAdapter",
]
