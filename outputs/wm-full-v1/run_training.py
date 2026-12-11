"""Run the standard trainer while caching the fixed, resized RGB inputs in RAM."""
from functools import lru_cache, wraps
import time

import cv2
from training.world_model import dataset, train

def timed(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        print(time.strftime("%H:%M:%S"), fn.__name__, "started", flush=True)
        result = fn(*args, **kwargs)
        print(time.strftime("%H:%M:%S"), fn.__name__, "completed", flush=True)
        return result
    return wrapper

if __name__ == "__main__":
    cv2.setNumThreads(1)
    dataset._load_rgb = lru_cache(maxsize=1536)(dataset._load_rgb)
    for name in ("train_base_world_model", "train_downstream_reader_scorer", "train_grip_adapter",
                 "train_frozen_base_head", "train_fixed_latent_replay", "train_joint_finetune", "train_direct_rgb_ranker"):
        setattr(train, name, timed(getattr(train, name)))
    train.main()
