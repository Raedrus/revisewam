"""Image projections with equal rank at deployment. No scene identity or reference pose."""

from dataclasses import dataclass
import numpy as np
from training.revision_v2.contracts import check
from training.revision_v226_release.model import Encoder
from training.revision_v226_transfer.forecast import fixed_scale

DIM = 12288
WIDTH = DIM + 1 + 6 + 3 * 12
FEATURES = ("G", "P", "GZ", "PZ", "Z")
ARMS = ("C", *FEATURES, "swap_P", "swap_PZ", *("diff_" + k for k in FEATURES))
HISTORY = (4, 3, len(ARMS), 4)
DISCRETE = HISTORY[:2] + (8, 4)


def unpack(x):
    check(
        type(x) is np.ndarray
        and x.ndim == 2
        and x.shape[1] == WIDTH
        and x.dtype == np.float32
        and 0 < len(x)
        and np.isfinite(x).all(),
        "Wrong evidence packet",
    )
    eye, z, goal, dynamics = np.split(x, [DIM, DIM + 1, DIM + 7], axis=1)
    check((abs(goal[:, -2:]) <= 1.000001).all(), "Unsupported command")
    return eye, z, goal, dynamics.reshape(len(x), 3, 12)


def packet(prefix, z):
    """One row per proposal, from the same masked DINO key and the frozen combined branch."""
    key, goals, effects = prefix
    check(
        key.shape == (DIM,)
        and goals.shape == (7, 6)
        and effects.shape == (3, 5, 7, 12)
        and np.ndim(z) == 0
        and np.isfinite(z),
        "Wrong projection",
    )
    x = np.column_stack(
        [
            np.broadcast_to(key, (7, DIM)),
            np.full(7, z),
            goals,
            effects[:, -1].transpose(1, 0, 2).reshape(7, 36),
        ]
    ).astype("<f4")
    unpack(x)
    return x


def projection(keys):
    """SVD of unordered pair differences, without centering the differences or using labels."""
    check(
        keys.ndim == 2 and len(keys) >= 8 and len(keys) % 2 == 0 and np.isfinite(keys).all(),
        "Unpaired inputs",
    )
    data = keys.astype(float)
    dx = data[1::2] - data[::2]
    gram = dx @ dx.T
    values, vectors = np.linalg.eigh(gram)
    check(values[-4] > max(1e-12, values[-1] * 1e-12), "Contrast rank below four")
    directions = dx.T @ (vectors[:, -4:] / np.sqrt(values[-4:]))
    # Canonicalize in image coordinates, independent of sample or pair orientation.
    signs = np.where(directions[np.argmax(abs(directions), axis=0), np.arange(4)] < 0, -1.0, 1.0)
    directions *= signs
    check(
        np.allclose(directions.T @ directions, np.eye(4), atol=1e-8, rtol=0),
        "Projection not orthogonal",
    )
    return Encoder((data.mean(0),), (directions,))


@dataclass(frozen=True)
class Visual:
    global_eye: Encoder
    paired_eye: Encoder
    mean: np.ndarray
    scale: np.ndarray

    @staticmethod
    def combine(x, g, p):
        # 2 action, 4 old image, 4 paired image, 1 sensor Z, 4 goal, 12 effects.
        keys, z, goal, dynamics = unpack(x)
        fixed = np.column_stack([goal[:, -2:], g((keys,)), p((keys,)), z, goal[:, :4]])
        return np.concatenate(
            (np.broadcast_to(fixed[:, None, :], (len(x), 3, 15)), dynamics), axis=2
        )

    @classmethod
    def fit(cls, x):
        key, _, goal, _ = unpack(x)
        check(
            len(x) % 2 == 0 and np.array_equal(goal[::2, -2:], goal[1::2, -2:]),
            "Pair changes command",
        )
        g = Encoder.learn((key,))
        p = projection(key)
        mean, scale = fixed_scale(cls.combine(x, g, p))
        mean[:, :2] = 0.0
        scale[:, :2] = 1.0
        return cls(g, p, mean, scale)

    def encode(self, x):
        out = (self.combine(x, self.global_eye, self.paired_eye) - self.mean) * self.scale
        check(np.isfinite(out).all() and out.shape == (len(x), 3, 27), "Invalid features")
        return out.astype(np.float32)


def channels(v, name):
    """All neural corrections have 23 inputs. Unused channels stay exactly zero."""
    check(name in (*FEATURES, "C") and v.ndim == 2 and v.shape[1] == 27, "Unknown ablation")
    out = np.zeros((len(v), 23), dtype=np.float32)
    out[:, :2] = v[:, :2]
    if name[0] in ("G", "P"):
        out[:, 2:6] = v[:, 2:6] if name[0] == "G" else v[:, 6:10]
        out[:, 6:22] = v[:, 11:27]
    if name.endswith("Z"):
        out[:, 22] = v[:, 10]
    return out


def exchange(x):
    check(len(x) % 2 == 0 and np.array_equal(x[::2, :2], x[1::2, :2]), "Invalid evidence swap")
    return x.reshape(-1, 2, x.shape[1])[:, ::-1].reshape(x.shape).copy()


def design(x, name):
    """Continuous argument-conditioned correction. Neither member needs a partner at inference."""
    check(name in FEATURES, "Unknown contrast predictor")
    v = channels(x, name)
    a, h = v[:, 0], v[:, 1]
    basis = np.column_stack([np.ones(len(v)), a, h, a * a, a * h])
    key = (
        v[:, 2:6]
        if name in ("G", "P")
        else v[:, 22:] if name == "Z" else np.column_stack([v[:, 2:6], v[:, 22]])
    )
    return (basis[:, :, None] * key[:, None, :]).reshape(len(x), -1)


def regression(d, y):
    check(
        len(d) == len(y) and len(d) % 2 == 0 and y.shape[1] == 4 and np.isfinite(y).all(),
        "Incomplete contrasts",
    )
    delta = d[1::2] - d[::2]
    gram = delta.T @ delta
    lam = float(np.trace(gram)) / gram.shape[0]
    check(lam > 0 and np.isfinite(lam), "No visible difference")
    return np.linalg.solve(gram + lam * np.eye(gram.shape[0]), delta.T @ (y[1::2] - y[::2])), lam
