"""Prespecified paired guide ranking with identical wrist codes across nest settings."""
import math

EPS = 1e-7


def reversal_score(margins):
    """Both prescribed margins must be positive for both wrist sources."""
    if len(margins) != 2 or any(len(row) != 2 for row in margins):
        raise ValueError("Expected two margins for each of two wrist sources")
    return int(all(math.isfinite(margin) and margin > EPS for row in margins for margin in row))
