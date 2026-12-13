"""Matched left/right free pickups on the unchanged B fixture."""
from itertools import product

NAME = "revision-study-coverage-dev-20261212-v1"
SEED = 476301
BLOCKS = 3
PLAN = "plans/revision-coverage.md"
CELLS = [dict(side=s, lip=l) for s, l in product(("left", "right"), ("near", "far"))]
