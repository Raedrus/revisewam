"""Bind the production terminal reviewer before loading the legacy pickup scene."""
import argparse
import sys

import torch

# Load the renderer from the production pool path before the scene adds the mini-pilot path.
from training.guide_reversal.review import pool_review

from .pickup import review, score
from .protocol import OUT, PYTHON, record_command


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage", "score"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not hasattr(pool_review, "stage"):
        raise RuntimeError("Expected the production pool terminal reviewer")
    record_command(OUT, [PYTHON, "-m", "training.known_geometry_vq.pickup_review", *sys.argv[1:]])
    torch.set_num_threads(1)
    if args.phase == "stage":
        review()
    else:
        score(torch.device(args.device))
